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

// Stage 4 - operator coverage.
//
// Each case builds a small LiteRT graph, partitions and compiles it with the
// compiler plugin, runs the bytecode through Dispatch and compares with an
// independent CPU implementation of the TFLite semantics. Runs on the bundled
// mock MIGraphX or, with --migraphx_lib=<path>|system, on a real MIGraphX (the
// "ref" target needs no GPU).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "litert/vendors/amd/amd_common.h"
#include "litert/vendors/amd/tests/host/test_common.h"

using namespace amdtest;

namespace {

using Floats = std::vector<float>;
using Ints = std::vector<int>;

struct Backend {
  const LiteRtCompilerPluginInterface_V1* plugin_api;
  LiteRtCompilerPlugin plugin;
  const LiteRtDispatchInterface_V1* dispatch;
  std::string soc;
};

Floats Random(size_t n, uint32_t seed, float lo = -1.f, float hi = 1.f) {
  Floats v(n);
  uint32_t s = seed * 2654435761u + 12345u;
  for (float& x : v) {
    s = s * 1664525u + 1013904223u;
    x = lo + (hi - lo) * static_cast<float>((s >> 8) & 0xFFFF) / 65535.f;
  }
  return v;
}

size_t Count(const Ints& d) {
  size_t n = 1;
  for (int v : d) n *= static_cast<size_t>(v);
  return n;
}

bool Close(const Floats& got, const Floats& want, float abs_tol,
           float rel_tol) {
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!(std::fabs(got[i] - want[i]) <=
          abs_tol + rel_tol * std::fabs(want[i])))
      return false;
  }
  return true;
}

// Partitions, compiles and runs `g`. Every op must be selected, so each case
// also proves that the partitioner and the lowering agree.
bool RunAmd(const Backend& b, LiteRtSubgraphT& g,
            const std::vector<Floats>& inputs, std::vector<Floats>* outputs) {
  LiteRtOpListT list;
  REQUIRE_OK(b.plugin_api->compiler_plugin_partition(b.plugin, b.soc.c_str(),
                                                     &g, &list));
  if (list.ops.size() != g.ops.size()) {
    std::fprintf(stderr, "  partitioner selected %zu of %zu ops\n",
                 list.ops.size(), g.ops.size());
    return false;
  }
  auto parts = fake::ExtractPartitions(g, list.ops);
  if (parts->subgraphs.size() != 1) return false;
  LiteRtCompiledResult result = nullptr;
  if (LiteRtStatus s = b.plugin_api->compiler_plugin_compile(
          b.plugin, b.soc.c_str(), parts.get(), &result);
      s != kLiteRtStatusOk) {
    std::fprintf(stderr, "  compile failed with status %d\n",
                 static_cast<int>(s));
    return false;
  }
  const void* code = nullptr;
  size_t size = 0;
  REQUIRE_OK(
      b.plugin_api->get_compiled_result_byte_code(result, 0, &code, &size));
  const std::string bytecode(static_cast<const char*>(code), size);
  const LiteRtMemBuffer mem{-1, bytecode.data(), 0, bytecode.size(), 0};
  std::vector<LiteRtRankedTensorType> in_types, out_types;
  for (LiteRtTensor t : parts->subgraphs[0]->inputs)
    in_types.push_back(t->type);
  for (LiteRtTensor t : parts->subgraphs[0]->outputs)
    out_types.push_back(t->type);
  const LiteRtStatus s =
      RunDispatch(b.dispatch, kLiteRtDispatchExecutableTypeMlModel, mem,
                  in_types, out_types, inputs, outputs);
  b.plugin_api->destroy_compiled_result(result);
  if (s != kLiteRtStatusOk)
    std::fprintf(stderr, "  dispatch failed with status %d\n",
                 static_cast<int>(s));
  return s == kLiteRtStatusOk;
}

void Expect(const char* name, const Backend& b, LiteRtSubgraphT& g,
            const std::vector<Floats>& in, const Floats& want,
            float abs_tol = 1e-5f, float rel_tol = 2e-4f) {
  std::vector<Floats> out;
  const bool ok = RunAmd(b, g, in, &out) && out.size() == 1 &&
                  Close(out[0], want, abs_tol, rel_tol);
  if (!ok) {
    std::fprintf(stderr, "stage4 case FAILED: %s\n", name);
    if (!out.empty()) {
      for (size_t i = 0; i < want.size() && i < 8; ++i) {
        std::fprintf(stderr, "  [%zu] got %g want %g\n", i,
                     i < out[0].size() ? out[0][i] : NAN, want[i]);
      }
    }
  }
  CHECK(ok);
}

// ---- Reference kernels (NHWC, TFLite semantics) ----

float Activate(float v, uint32_t act) {
  switch (act) {
    case 1:
      return std::fmax(v, 0.f);
    case 2:
      return std::fmin(std::fmax(v, -1.f), 1.f);
    case 3:
      return std::fmin(std::fmax(v, 0.f), 6.f);
    case 4:
      return std::tanh(v);
    default:
      return v;
  }
}

int OutSize(bool same, int in, int k, int s, int d) {
  const int span = (k - 1) * d + 1;
  return same ? (in + s - 1) / s : (in - span) / s + 1;
}
int PadBefore(bool same, int in, int k, int s, int d) {
  if (!same) return 0;
  const int out = OutSize(true, in, k, s, d);
  return std::max((out - 1) * s + (k - 1) * d + 1 - in, 0) / 2;
}

struct Window {
  bool same = true;
  int sh = 1, sw = 1, dh = 1, dw = 1;
};

// Filter is [O, KH, KW, I] (groups = C / I) or, when `multiplier` > 0, [1, KH,
// KW, C * multiplier].
Floats RefConv(const Floats& x, const Ints& xd, const Floats& w, const Ints& wd,
               const Floats& bias, const Window& win, uint32_t act,
               int multiplier = 0) {
  const int n = xd[0], h = xd[1], wi = xd[2], c = xd[3];
  const int o = wd[multiplier ? 3 : 0], kh = wd[1], kw = wd[2], ic = wd[3];
  const int oh = OutSize(win.same, h, kh, win.sh, win.dh),
            ow = OutSize(win.same, wi, kw, win.sw, win.dw);
  const int pt = PadBefore(win.same, h, kh, win.sh, win.dh),
            pl = PadBefore(win.same, wi, kw, win.sw, win.dw);
  const int groups = multiplier ? c : c / ic;
  Floats y(static_cast<size_t>(n) * oh * ow * o);
  for (int b = 0; b < n; ++b)
    for (int i = 0; i < oh; ++i)
      for (int j = 0; j < ow; ++j)
        for (int co = 0; co < o; ++co) {
          float acc = bias.empty() ? 0.f : bias[co];
          for (int ky = 0; ky < kh; ++ky)
            for (int kx = 0; kx < kw; ++kx) {
              const int iy = i * win.sh - pt + ky * win.dh,
                        ix = j * win.sw - pl + kx * win.dw;
              if (iy < 0 || iy >= h || ix < 0 || ix >= wi) continue;
              const float* xp =
                  &x[((static_cast<size_t>(b) * h + iy) * wi + ix) * c];
              if (multiplier) {
                acc += xp[co / multiplier] *
                       w[(static_cast<size_t>(ky) * kw + kx) * o + co];
              } else {
                const int g = co / (o / groups);
                for (int ci = 0; ci < ic; ++ci) {
                  acc +=
                      xp[g * ic + ci] *
                      w[((static_cast<size_t>(co) * kh + ky) * kw + kx) * ic +
                        ci];
                }
              }
            }
          y[((static_cast<size_t>(b) * oh + i) * ow + j) * o + co] =
              Activate(acc, act);
        }
  return y;
}

// Average pooling excludes the padding from the divisor, as TFLite does.
Floats RefPool(const Floats& x, const Ints& xd, int kh, int kw,
               const Window& win, bool average, uint32_t act) {
  const int n = xd[0], h = xd[1], wi = xd[2], c = xd[3];
  const int oh = OutSize(win.same, h, kh, win.sh, 1),
            ow = OutSize(win.same, wi, kw, win.sw, 1);
  const int pt = PadBefore(win.same, h, kh, win.sh, 1),
            pl = PadBefore(win.same, wi, kw, win.sw, 1);
  Floats y(static_cast<size_t>(n) * oh * ow * c);
  for (int b = 0; b < n; ++b)
    for (int i = 0; i < oh; ++i)
      for (int j = 0; j < ow; ++j)
        for (int ch = 0; ch < c; ++ch) {
          float sum = 0.f, best = -INFINITY;
          int count = 0;
          for (int ky = 0; ky < kh; ++ky)
            for (int kx = 0; kx < kw; ++kx) {
              const int iy = i * win.sh - pt + ky, ix = j * win.sw - pl + kx;
              if (iy < 0 || iy >= h || ix < 0 || ix >= wi) continue;
              const float v =
                  x[((static_cast<size_t>(b) * h + iy) * wi + ix) * c + ch];
              sum += v, best = std::fmax(best, v), ++count;
            }
          y[((static_cast<size_t>(b) * oh + i) * ow + j) * c + ch] =
              Activate(average ? sum / static_cast<float>(count) : best, act);
        }
  return y;
}

Floats RefFullyConnected(const Floats& x, int m, int k, const Floats& w, int n,
                         const Floats& bias, uint32_t act) {
  Floats y(static_cast<size_t>(m) * n);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      float acc = bias.empty() ? 0.f : bias[j];
      for (int t = 0; t < k; ++t)
        acc += x[static_cast<size_t>(i) * k + t] *
               w[static_cast<size_t>(j) * k + t];
      y[static_cast<size_t>(i) * n + j] = Activate(acc, act);
    }
  return y;
}

Floats RefSoftmax(const Floats& x, int rows, int cols) {
  Floats y(x.size());
  for (int r = 0; r < rows; ++r) {
    float mx = -INFINITY, sum = 0.f;
    for (int k = 0; k < cols; ++k) mx = std::fmax(mx, x[r * cols + k]);
    for (int k = 0; k < cols; ++k) sum += std::exp(x[r * cols + k] - mx);
    for (int k = 0; k < cols; ++k)
      y[r * cols + k] = std::exp(x[r * cols + k] - mx) / sum;
  }
  return y;
}

// Value of a broadcast operand at the flat index of the output.
float At(const Floats& v, const Ints& vd, const Ints& od, size_t flat) {
  size_t idx = 0, vstride = 1, rem = flat;
  for (size_t i = 0; i < od.size(); ++i) {  // innermost axis first
    const size_t coord = rem % static_cast<size_t>(od[od.size() - 1 - i]);
    rem /= static_cast<size_t>(od[od.size() - 1 - i]);
    if (i < vd.size()) {
      const int dim = vd[vd.size() - 1 - i];
      if (dim != 1) idx += coord * vstride;
      vstride *= static_cast<size_t>(dim);
    }
  }
  return v[idx];
}

LiteRtTensor Input(LiteRtSubgraphT& g, const Ints& dims) {
  LiteRtTensor t = fake::AddTensor(g, dims);
  g.inputs.push_back(t);
  return t;
}

fake::OpOptions Opts(const Window& w, uint32_t act) {
  fake::OpOptions o;
  o.padding = w.same ? 0 : 1;
  o.stride_h = w.sh, o.stride_w = w.sw, o.dilation_h = w.dh,
  o.dilation_w = w.dw;
  o.fused_activation = act;
  return o;
}

void CaseBinary(const Backend& b, const char* name, LiteRtOpCode code,
                const Ints& ad, const Ints& bd, bool b_const, uint32_t act,
                uint32_t seed) {
  LiteRtSubgraphT g;
  Ints od(std::max(ad.size(), bd.size()), 1);
  for (size_t i = 0; i < od.size(); ++i) {
    const int a = i < ad.size() ? ad[ad.size() - 1 - i] : 1,
              c = i < bd.size() ? bd[bd.size() - 1 - i] : 1;
    od[od.size() - 1 - i] = std::max(a, c);
  }
  const Floats av = Random(Count(ad), seed, 0.5f, 2.f),
               bv = Random(Count(bd), seed + 1, 0.5f, 2.f);
  LiteRtTensor a = Input(g, ad);
  LiteRtTensor c = b_const ? fake::AddConstant(g, bd, bv) : Input(g, bd);
  LiteRtTensor y = fake::AddTensor(g, od);
  fake::OpOptions o;
  o.fused_activation = act;
  fake::AddOp(g, code, {a, c}, y, o);
  g.outputs = {y};
  Floats want(Count(od));
  for (size_t i = 0; i < want.size(); ++i) {
    const float x = At(av, ad, od, i), z = At(bv, bd, od, i);
    float r = code == kLiteRtOpCodeTflAdd       ? x + z
              : code == kLiteRtOpCodeTflSub     ? x - z
              : code == kLiteRtOpCodeTflMul     ? x * z
              : code == kLiteRtOpCodeTflMaximum ? std::fmax(x, z)
              : code == kLiteRtOpCodeTflMinimum ? std::fmin(x, z)
                                                : x / z;
    want[i] = Activate(r, act);
  }
  std::vector<Floats> in = {av};
  if (!b_const) in.push_back(bv);
  Expect(name, b, g, in, want);
}

float RefUnary(LiteRtOpCode code, float v) {
  switch (code) {
    case kLiteRtOpCodeTflRelu6:
      return Activate(v, 3);
    case kLiteRtOpCodeTflReluN1To1:
      return Activate(v, 2);
    case kLiteRtOpCodeTflLogistic:
      return 1.f / (1.f + std::exp(-v));
    case kLiteRtOpCodeTflExp:
      return std::exp(v);
    case kLiteRtOpCodeTflLog:
      return std::log(v);
    case kLiteRtOpCodeTflSqrt:
      return std::sqrt(v);
    case kLiteRtOpCodeTflRsqrt:
      return 1.f / std::sqrt(v);
    case kLiteRtOpCodeTflNeg:
      return -v;
    case kLiteRtOpCodeTflAbs:
      return std::fabs(v);
    case kLiteRtOpCodeTflSin:
      return std::sin(v);
    case kLiteRtOpCodeTflCos:
      return std::cos(v);
    default:
      return std::tanh(v);
  }
}

void CaseUnary(const Backend& b, const char* name, LiteRtOpCode code,
               uint32_t seed, float lo = -9.f, float hi = 9.f) {
  LiteRtSubgraphT g;
  const Ints d = {2, 3, 4};
  LiteRtTensor x = Input(g, d), y = fake::AddTensor(g, d);
  fake::AddOp(g, code, {x}, y);
  g.outputs = {y};
  Floats xin = Random(Count(d), seed, lo, hi), want(xin.size());
  for (size_t i = 0; i < xin.size(); ++i) want[i] = RefUnary(code, xin[i]);
  Expect(name, b, g, {xin}, want);
}

void CaseFullyConnected(const Backend& b, const char* name, const Ints& xd,
                        int n, bool bias, bool keep, uint32_t act,
                        uint32_t seed) {
  LiteRtSubgraphT g;
  const int k = xd.back(), m = static_cast<int>(Count(xd)) / k;
  const Floats w = Random(static_cast<size_t>(n) * k, seed + 1),
               bv = bias ? Random(n, seed + 2) : Floats{};
  LiteRtTensor x = Input(g, xd);
  std::vector<LiteRtTensor> ins = {x, fake::AddConstant(g, {n, k}, w)};
  if (bias) ins.push_back(fake::AddConstant(g, {n}, bv));
  Ints od = {m, n};
  if (keep) {
    od = xd;
    od.back() = n;
  }
  LiteRtTensor y = fake::AddTensor(g, od);
  fake::OpOptions o;
  o.keep_dims = keep;
  o.fused_activation = act;
  fake::AddOp(g, kLiteRtOpCodeTflFullyConnected, ins, y, o);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Expect(name, b, g, {xin}, RefFullyConnected(xin, m, k, w, n, bv, act));
}

void CaseConv(const Backend& b, const char* name, const Ints& xd,
              const Ints& wd, bool bias, const Window& win, uint32_t act,
              uint32_t seed, int multiplier = 0) {
  LiteRtSubgraphT g;
  const int o = wd[multiplier ? 3 : 0];
  const Floats w = Random(Count(wd), seed + 1),
               bv = bias ? Random(o, seed + 2) : Floats{};
  LiteRtTensor x = Input(g, xd);
  std::vector<LiteRtTensor> ins = {x, fake::AddConstant(g, wd, w)};
  if (bias) ins.push_back(fake::AddConstant(g, {o}, bv));
  const Ints od = {xd[0], OutSize(win.same, xd[1], wd[1], win.sh, win.dh),
                   OutSize(win.same, xd[2], wd[2], win.sw, win.dw), o};
  LiteRtTensor y = fake::AddTensor(g, od);
  fake::OpOptions opts = Opts(win, act);
  opts.depth_multiplier = multiplier;
  fake::AddOp(
      g, multiplier ? kLiteRtOpCodeTflDepthwiseConv2d : kLiteRtOpCodeTflConv2d,
      ins, y, opts);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Expect(name, b, g, {xin}, RefConv(xin, xd, w, wd, bv, win, act, multiplier));
}

void CasePool(const Backend& b, const char* name, const Ints& xd, int kh,
              int kw, const Window& win, bool average, uint32_t act,
              uint32_t seed) {
  LiteRtSubgraphT g;
  LiteRtTensor x = Input(g, xd);
  const Ints od = {xd[0], OutSize(win.same, xd[1], kh, win.sh, 1),
                   OutSize(win.same, xd[2], kw, win.sw, 1), xd[3]};
  LiteRtTensor y = fake::AddTensor(g, od);
  fake::OpOptions o = Opts(win, act);
  o.filter_h = kh, o.filter_w = kw;
  fake::AddOp(
      g, average ? kLiteRtOpCodeTflAveragePool2d : kLiteRtOpCodeTflMaxPool2d,
      {x}, y, o);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed, -2.f, 2.f);
  Expect(name, b, g, {xin}, RefPool(xin, xd, kh, kw, win, average, act));
}

void CaseSoftmax(const Backend& b, const char* name, const Ints& xd,
                 uint32_t seed) {
  LiteRtSubgraphT g;
  LiteRtTensor x = Input(g, xd), y = fake::AddTensor(g, xd);
  fake::AddOp(g, kLiteRtOpCodeTflSoftmax, {x}, y);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed, -4.f, 4.f);
  Expect(name, b, g, {xin},
         RefSoftmax(xin, static_cast<int>(Count(xd)) / xd.back(), xd.back()));
}

// reshape(x) followed by an add, to check that the reshaped value composes with
// later ops.
void CaseReshape(const Backend& b, const char* name, const Ints& xd,
                 const Ints& od, uint32_t seed,
                 LiteRtOpCode code = kLiteRtOpCodeTflReshape) {
  LiteRtSubgraphT g;
  LiteRtTensor x = Input(g, xd), r = fake::AddTensor(g, od),
               y = fake::AddTensor(g, od);
  const Floats cv = Random(Count(od), seed + 1);
  std::vector<LiteRtTensor> in = {x};
  if (code == kLiteRtOpCodeTflExpandDims)
    in.push_back(fake::AddInt32Constant(g, {1}, {1}));
  fake::AddOp(g, code, in, r);
  fake::AddOp(g, kLiteRtOpCodeTflAdd, {r, fake::AddConstant(g, od, cv)}, y);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Floats want(xin.size());
  for (size_t i = 0; i < want.size(); ++i) want[i] = xin[i] + cv[i];
  Expect(name, b, g, {xin}, want);
}

void CaseConcat(const Backend& b, const char* name,
                const std::vector<Ints>& dims, int axis, uint32_t act,
                uint32_t seed) {
  LiteRtSubgraphT g;
  const int rank = static_cast<int>(dims[0].size()),
            ax = axis < 0 ? axis + rank : axis;
  Ints od = dims[0];
  od[ax] = 0;
  std::vector<LiteRtTensor> ins;
  std::vector<Floats> data;
  for (size_t i = 0; i < dims.size(); ++i) {
    ins.push_back(Input(g, dims[i]));
    data.push_back(Random(Count(dims[i]), seed + static_cast<uint32_t>(i)));
    od[ax] += dims[i][ax];
  }
  LiteRtTensor y = fake::AddTensor(g, od);
  fake::OpOptions o;
  o.axis = axis;
  o.fused_activation = act;
  fake::AddOp(g, kLiteRtOpCodeTflConcatenation, ins, y, o);
  g.outputs = {y};
  size_t outer = 1, inner = 1;
  for (int i = 0; i < ax; ++i) outer *= static_cast<size_t>(od[i]);
  for (int i = ax + 1; i < rank; ++i) inner *= static_cast<size_t>(od[i]);
  Floats want;
  for (size_t o_i = 0; o_i < outer; ++o_i) {
    for (size_t t = 0; t < dims.size(); ++t) {
      const size_t chunk = static_cast<size_t>(dims[t][ax]) * inner;
      for (size_t k = 0; k < chunk; ++k)
        want.push_back(Activate(data[t][o_i * chunk + k], act));
    }
  }
  Expect(name, b, g, data, want);
}

void CaseMean(const Backend& b, const char* name, const Ints& xd,
              const std::vector<int32_t>& axes, bool keep, uint32_t seed,
              bool is_sum = false) {
  LiteRtSubgraphT g;
  LiteRtTensor x = Input(g, xd);
  LiteRtTensor ax =
      fake::AddInt32Constant(g, {static_cast<int>(axes.size())}, axes);
  const int rank = static_cast<int>(xd.size());
  std::vector<bool> reduced(rank, false);
  for (int32_t a : axes) reduced[a < 0 ? a + rank : a] = true;
  Ints od;
  for (int i = 0; i < rank; ++i) {
    if (!reduced[i])
      od.push_back(xd[i]);
    else if (keep)
      od.push_back(1);
  }
  LiteRtTensor y = fake::AddTensor(g, od);
  fake::OpOptions o;
  o.keep_dims = keep;
  fake::AddOp(g, is_sum ? kLiteRtOpCodeTflSum : kLiteRtOpCodeTflMean, {x, ax},
              y, o);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Floats sum(Count(od), 0.f);
  size_t per_out = 1;
  for (int i = 0; i < rank; ++i)
    per_out *= reduced[i] ? static_cast<size_t>(xd[i]) : 1;
  for (size_t flat = 0; flat < xin.size(); ++flat) {
    size_t rem = flat, out_idx = 0, out_stride = 1;
    for (int i = rank - 1; i >= 0; --i) {
      const size_t coord = rem % static_cast<size_t>(xd[i]);
      rem /= static_cast<size_t>(xd[i]);
      if (!reduced[i]) {
        out_idx += coord * out_stride;
        out_stride *= static_cast<size_t>(xd[i]);
      }
    }
    sum[out_idx] += xin[flat];
  }
  if (!is_sum) {
    for (float& v : sum) v /= static_cast<float>(per_out);
  }
  Expect(name, b, g, {xin}, sum);
}

void CaseTranspose(const Backend& b, const char* name, const Ints& xd,
                   const std::vector<int32_t>& perm, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t rank = xd.size();
  Ints od(rank);
  for (size_t i = 0; i < rank; ++i) od[i] = xd[perm[i]];
  LiteRtTensor x = Input(g, xd), y = fake::AddTensor(g, od);
  LiteRtTensor p = fake::AddInt32Constant(g, {static_cast<int>(rank)}, perm);
  fake::AddOp(g, kLiteRtOpCodeTflTranspose, {x, p}, y);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Floats want(xin.size());
  std::vector<size_t> xs(rank, 1);
  for (size_t i = rank - 1; i > 0; --i)
    xs[i - 1] = xs[i] * static_cast<size_t>(xd[i]);
  for (size_t flat = 0; flat < want.size(); ++flat) {
    size_t rem = flat, src = 0;
    for (size_t i = rank; i-- > 0;) {  // innermost output axis first
      const size_t coord = rem % static_cast<size_t>(od[i]);
      rem /= static_cast<size_t>(od[i]);
      src += coord * xs[perm[i]];
    }
    want[flat] = xin[src];
  }
  Expect(name, b, g, {xin}, want);
}

// `pads` holds (begin, end) per axis, like the TFLite paddings tensor.
void CasePad(const Backend& b, const char* name, const Ints& xd,
             const std::vector<int32_t>& pads, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t rank = xd.size();
  Ints od(rank);
  for (size_t i = 0; i < rank; ++i)
    od[i] = xd[i] + pads[2 * i] + pads[2 * i + 1];
  LiteRtTensor x = Input(g, xd), y = fake::AddTensor(g, od);
  LiteRtTensor p = fake::AddInt32Constant(g, {static_cast<int>(rank), 2}, pads);
  fake::AddOp(g, kLiteRtOpCodeTflPad, {x, p}, y);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Floats want(Count(od), 0.f);
  std::vector<size_t> os(rank, 1);
  for (size_t i = rank - 1; i > 0; --i)
    os[i - 1] = os[i] * static_cast<size_t>(od[i]);
  for (size_t flat = 0; flat < xin.size(); ++flat) {
    size_t rem = flat, dst = 0;
    for (size_t i = rank; i-- > 0;) {
      const size_t coord = rem % static_cast<size_t>(xd[i]);
      rem /= static_cast<size_t>(xd[i]);
      dst += (coord + static_cast<size_t>(pads[2 * i])) * os[i];
    }
    want[dst] = xin[flat];
  }
  Expect(name, b, g, {xin}, want);
}

// An int32 input travels through the float-typed test plumbing as raw bits.
Floats Bits(const std::vector<int32_t>& v) {
  Floats f(v.size());
  std::memcpy(f.data(), v.data(), v.size() * sizeof(int32_t));
  return f;
}

std::vector<size_t> RowStrides(const Ints& d) {
  std::vector<size_t> s(d.size(), 1);
  for (size_t i = d.size() - 1; i > 0; --i)
    s[i - 1] = s[i] * static_cast<size_t>(d[i]);
  return s;
}

void CaseSlice(const Backend& b, const char* name, const Ints& xd,
               const std::vector<int32_t>& begin,
               const std::vector<int32_t>& size, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t rank = xd.size();
  Ints od(rank);
  for (size_t i = 0; i < rank; ++i)
    od[i] = size[i] < 0 ? xd[i] - begin[i] : size[i];
  LiteRtTensor x = Input(g, xd), y = fake::AddTensor(g, od);
  LiteRtTensor bg = fake::AddInt32Constant(g, {static_cast<int>(rank)}, begin);
  LiteRtTensor sz = fake::AddInt32Constant(g, {static_cast<int>(rank)}, size);
  fake::AddOp(g, kLiteRtOpCodeTflSlice, {x, bg, sz}, y);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Floats want(Count(od));
  const std::vector<size_t> xs = RowStrides(xd), os = RowStrides(od);
  for (size_t flat = 0; flat < want.size(); ++flat) {
    size_t src = 0;
    for (size_t d = 0; d < rank; ++d) {
      src += ((flat / os[d]) % static_cast<size_t>(od[d]) +
              static_cast<size_t>(begin[d])) *
             xs[d];
    }
    want[flat] = xin[src];
  }
  Expect(name, b, g, {xin}, want);
}

void CaseBroadcastTo(const Backend& b, const char* name, const Ints& xd,
                     const std::vector<int32_t>& shape, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t rank = shape.size();
  const Ints od(shape.begin(), shape.end());
  LiteRtTensor x = Input(g, xd), y = fake::AddTensor(g, od);
  LiteRtTensor s = fake::AddInt32Constant(g, {static_cast<int>(rank)}, shape);
  fake::AddOp(g, kLiteRtOpCodeTflBroadcastTo, {x, s}, y);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Floats want(Count(od));
  const std::vector<size_t> xs = RowStrides(xd), os = RowStrides(od);
  for (size_t flat = 0; flat < want.size(); ++flat) {
    size_t src = 0;
    for (size_t d = rank - xd.size(); d < rank; ++d) {
      const size_t xi = d - (rank - xd.size());
      if (xd[xi] != 1)
        src += ((flat / os[d]) % static_cast<size_t>(od[d])) * xs[xi];
    }
    want[flat] = xin[src];
  }
  Expect(name, b, g, {xin}, want);
}

// `start` is the TFLite start vector (clamped so the update fits); it is a
// runtime input when `runtime`.
void CaseDynamicUpdateSlice(const Backend& b, const char* name, const Ints& xd,
                            const Ints& ud, const std::vector<int32_t>& start,
                            bool runtime, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t rank = xd.size();
  LiteRtTensor x = Input(g, xd), u = Input(g, ud), y = fake::AddTensor(g, xd),
               s = nullptr;
  if (runtime) {
    s = Input(g, {static_cast<int>(rank)});
    s->type.element_type = kLiteRtElementTypeInt32;
  } else {
    s = fake::AddInt32Constant(g, {static_cast<int>(rank)}, start);
  }
  fake::AddOp(g, kLiteRtOpCodeTflDynamicUpdateSlice, {x, u, s}, y);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed), uin = Random(Count(ud), seed + 1);
  Floats want = xin;
  const std::vector<size_t> xs = RowStrides(xd), us = RowStrides(ud);
  std::vector<size_t> at(rank);
  for (size_t d = 0; d < rank; ++d)
    at[d] = static_cast<size_t>(std::min(std::max(start[d], 0), xd[d] - ud[d]));
  for (size_t flat = 0; flat < uin.size(); ++flat) {
    size_t dst = 0;
    for (size_t d = 0; d < rank; ++d)
      dst += ((flat / us[d]) % static_cast<size_t>(ud[d]) + at[d]) * xs[d];
    want[dst] = uin[flat];
  }
  std::vector<Floats> in = {xin, uin};
  if (runtime) in.push_back(Bits(start));
  Expect(name, b, g, in, want);
}

void CaseBatchMatmul(const Backend& b, const char* name, const Ints& xd,
                     const Ints& yd, bool adj_x, bool adj_y, bool y_const,
                     uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t rank = xd.size();
  const int m = adj_x ? xd[rank - 1] : xd[rank - 2],
            k = adj_x ? xd[rank - 2] : xd[rank - 1];
  const int n = adj_y ? yd[rank - 2] : yd[rank - 1];
  Ints od(xd.begin(), xd.end() - 2);
  od.push_back(m);
  od.push_back(n);
  const Floats xv = Random(Count(xd), seed), yv = Random(Count(yd), seed + 1);
  LiteRtTensor x = Input(g, xd);
  LiteRtTensor y = y_const ? fake::AddConstant(g, yd, yv) : Input(g, yd);
  LiteRtTensor out = fake::AddTensor(g, od);
  fake::OpOptions o;
  o.adj_x = adj_x;
  o.adj_y = adj_y;
  fake::AddOp(g, kLiteRtOpCodeTflBatchMatmul, {x, y}, out, o);
  g.outputs = {out};
  const size_t batches =
      Count(od) / (static_cast<size_t>(m) * static_cast<size_t>(n));
  Floats want(Count(od), 0.f);
  for (size_t bi = 0; bi < batches; ++bi) {
    const float* xp = &xv[bi * static_cast<size_t>(xd[rank - 2]) *
                          static_cast<size_t>(xd[rank - 1])];
    const float* yp = &yv[bi * static_cast<size_t>(yd[rank - 2]) *
                          static_cast<size_t>(yd[rank - 1])];
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        float acc = 0.f;
        for (int t = 0; t < k; ++t) {
          const float a =
              adj_x ? xp[t * xd[rank - 1] + i] : xp[i * xd[rank - 1] + t];
          const float c =
              adj_y ? yp[j * yd[rank - 1] + t] : yp[t * yd[rank - 1] + j];
          acc += a * c;
        }
        want[(bi * static_cast<size_t>(m) + static_cast<size_t>(i)) *
                 static_cast<size_t>(n) +
             static_cast<size_t>(j)] = acc;
      }
    }
  }
  std::vector<Floats> in = {xv};
  if (!y_const) in.push_back(yv);
  Expect(name, b, g, in, want, 1e-5f, 1e-4f);
}

// conv -> relu6 -> depthwise -> average pool -> reshape -> fully connected ->
// softmax in one program.
void CaseTinyNetwork(const Backend& b, uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints xd = {2, 8, 8, 3}, w1d = {4, 3, 3, 3}, w2d = {1, 3, 3, 4};
  const Window same2{true, 2, 2, 1, 1}, same1{true, 1, 1, 1, 1},
      valid2{false, 2, 2, 1, 1};
  const Floats w1 = Random(Count(w1d), seed + 1), b1 = Random(4, seed + 2),
               w2 = Random(Count(w2d), seed + 3), wf = Random(5 * 16, seed + 4),
               bf = Random(5, seed + 5);
  LiteRtTensor x = Input(g, xd);
  LiteRtTensor c1 = fake::AddTensor(g, {2, 4, 4, 4}),
               c2 = fake::AddTensor(g, {2, 4, 4, 4});
  LiteRtTensor p = fake::AddTensor(g, {2, 2, 2, 4}),
               r = fake::AddTensor(g, {2, 16});
  LiteRtTensor f = fake::AddTensor(g, {2, 5}), y = fake::AddTensor(g, {2, 5});
  fake::AddOp(g, kLiteRtOpCodeTflConv2d,
              {x, fake::AddConstant(g, w1d, w1), fake::AddConstant(g, {4}, b1)},
              c1, Opts(same2, 3));
  fake::OpOptions dw = Opts(same1, 1);
  dw.depth_multiplier = 1;
  fake::AddOp(g, kLiteRtOpCodeTflDepthwiseConv2d,
              {c1, fake::AddConstant(g, w2d, w2)}, c2, dw);
  fake::OpOptions pool = Opts(valid2, 0);
  pool.filter_h = pool.filter_w = 2;
  fake::AddOp(g, kLiteRtOpCodeTflAveragePool2d, {c2}, p, pool);
  fake::AddOp(g, kLiteRtOpCodeTflReshape, {p}, r);
  fake::OpOptions fc;
  fake::AddOp(
      g, kLiteRtOpCodeTflFullyConnected,
      {r, fake::AddConstant(g, {5, 16}, wf), fake::AddConstant(g, {5}, bf)}, f,
      fc);
  fake::AddOp(g, kLiteRtOpCodeTflSoftmax, {f}, y);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed, -2.f, 2.f);
  Floats t = RefConv(xin, xd, w1, w1d, b1, same2, 3);
  t = RefConv(t, {2, 4, 4, 4}, w2, w2d, {}, same1, 1, 1);
  t = RefPool(t, {2, 4, 4, 4}, 2, 2, valid2, true, 0);
  t = RefFullyConnected(t, 2, 16, wf, 5, bf, 0);
  Expect("tiny network", b, g, {xin}, RefSoftmax(t, 2, 5));
}

// Converts every tensor of the graph to fp16, including the constants.
void MakeHalf(LiteRtSubgraphT& g) {
  for (auto& t : g.tensors) {
    t->type.element_type = kLiteRtElementTypeFloat16;
    if (t->weights.empty()) continue;
    const size_t n = t->weights.size() / sizeof(float);
    std::vector<float> f(n);
    std::memcpy(f.data(), t->weights.data(), t->weights.size());
    t->weights.resize(n * sizeof(uint16_t));
    for (size_t i = 0; i < n; ++i) {
      const uint16_t h = FloatToHalf(f[i]);
      std::memcpy(&t->weights[i * sizeof(uint16_t)], &h, sizeof(h));
    }
  }
}

Floats RoundHalf(Floats v) {
  for (float& x : v) x = HalfToFloat(FloatToHalf(x));
  return v;
}

// fp16 exercises the half literals of the fused clip and the half data type
// mapping.
void CaseHalf(const Backend& b) {
  {
    LiteRtSubgraphT g;
    const Ints xd = {1, 5, 5, 3}, wd = {4, 3, 3, 3};
    const Window same{true, 1, 1, 1, 1};
    const Floats w = Random(Count(wd), 201), bv = Random(4, 202);
    LiteRtTensor x = Input(g, xd), y = fake::AddTensor(g, {1, 5, 5, 4});
    fake::AddOp(g, kLiteRtOpCodeTflConv2d,
                {x, fake::AddConstant(g, wd, w), fake::AddConstant(g, {4}, bv)},
                y, Opts(same, 3));
    g.outputs = {y};
    MakeHalf(g);
    const Floats xin = Random(Count(xd), 200, -3.f, 3.f);
    Expect(
        "fp16 conv relu6", b, g, {xin},
        RefConv(RoundHalf(xin), xd, RoundHalf(w), wd, RoundHalf(bv), same, 3),
        3e-2f, 3e-2f);
  }
  {
    LiteRtSubgraphT g;
    const Floats w = Random(4 * 6, 211), bv = Random(4, 212);
    LiteRtTensor x = Input(g, {3, 6}), f = fake::AddTensor(g, {3, 4}),
                 y = fake::AddTensor(g, {3, 4});
    fake::OpOptions o;
    o.fused_activation = 2;
    fake::AddOp(
        g, kLiteRtOpCodeTflFullyConnected,
        {x, fake::AddConstant(g, {4, 6}, w), fake::AddConstant(g, {4}, bv)}, f,
        o);
    fake::AddOp(g, kLiteRtOpCodeTflSoftmax, {f}, y);
    g.outputs = {y};
    MakeHalf(g);
    const Floats xin = Random(18, 210, -2.f, 2.f);
    Floats t = RefFullyConnected(RoundHalf(xin), 3, 6, RoundHalf(w), 4,
                                 RoundHalf(bv), 2);
    Expect("fp16 fully connected n1 to 1 softmax", b, g, {xin},
           RefSoftmax(t, 3, 4), 2e-2f, 2e-2f);
  }
}

// Variants the lowering cannot express must stay on the host.
void CaseRejections(const Backend& b) {
  auto selected = [&](LiteRtSubgraphT& g) {
    LiteRtOpListT list;
    REQUIRE_OK(b.plugin_api->compiler_plugin_partition(b.plugin, b.soc.c_str(),
                                                       &g, &list));
    return list.ops.size();
  };
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 5}), y = fake::AddTensor(g, {2, 5});
    fake::OpOptions o;
    o.beta = 2.f;
    fake::AddOp(g, kLiteRtOpCodeTflSoftmax, {x}, y, o);
    CHECK(selected(g) == 0);  // beta other than 1
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 5}),
                 w = fake::AddConstant(g, {3, 5}, Random(15, 1)),
                 y = fake::AddTensor(g, {2, 3});
    fake::OpOptions o;
    o.weights_format = 1;
    fake::AddOp(g, kLiteRtOpCodeTflFullyConnected, {x, w}, y, o);
    CHECK(selected(g) == 0);  // shuffled weights
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {1, 5, 5, 3}),
                 w = fake::AddConstant(g, {4, 3, 3, 3}, Random(108, 1));
    LiteRtTensor y = fake::AddTensor(
        g, {1, 4, 4, 4});  // SAME with stride 1 would give 5 x 5
    fake::AddOp(g, kLiteRtOpCodeTflConv2d, {x, w}, y, Opts(Window{}, 0));
    CHECK(selected(g) == 0);  // output size does not match the padding rule
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {1, 5, 5, 2}),
                 w = fake::AddConstant(g, {1, 3, 3, 6}, Random(54, 1));
    LiteRtTensor y = fake::AddTensor(g, {1, 5, 5, 6});
    fake::OpOptions o = Opts(Window{}, 0);
    o.depth_multiplier = 2;  // 2 channels * 2 is 4, not 6
    fake::AddOp(g, kLiteRtOpCodeTflDepthwiseConv2d, {x, w}, y, o);
    CHECK(selected(g) == 0);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 3, 4}), axes = Input(g, {1}),
                 y = fake::AddTensor(g, {2, 4});
    axes->type.element_type = kLiteRtElementTypeInt32;
    fake::AddOp(g, kLiteRtOpCodeTflMean, {x, axes}, y);
    CHECK(selected(g) == 0);  // the axes must be a constant
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 4}), y = fake::AddTensor(g, {3, 3});
    fake::AddOp(g, kLiteRtOpCodeTflReshape, {x}, y);
    CHECK(selected(g) == 0);  // element count changes
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor a = Input(g, {2, 3}), c = Input(g, {2, 4}),
                 y = fake::AddTensor(g, {2, 8});
    fake::OpOptions o;
    o.axis = 1;
    fake::AddOp(g, kLiteRtOpCodeTflConcatenation, {a, c}, y, o);
    CHECK(selected(g) == 0);  // 3 + 4 is not 8
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 3}),
                 p = fake::AddInt32Constant(g, {2}, {0, 0}),
                 y = fake::AddTensor(g, {2, 3});
    fake::AddOp(g, kLiteRtOpCodeTflTranspose, {x, p}, y);
    CHECK(selected(g) == 0);  // not a permutation
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 3}),
                 p = fake::AddInt32Constant(g, {2, 2}, {1, 1, 0, 0}),
                 y = fake::AddTensor(g, {4, 4});
    fake::AddOp(g, kLiteRtOpCodeTflPad, {x, p}, y);
    CHECK(selected(g) == 0);  // the paddings give 4 x 3, not 4 x 4
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 4, 5}), y = Input(g, {1, 5, 6}),
                 out = fake::AddTensor(g, {2, 4, 6});
    fake::AddOp(g, kLiteRtOpCodeTflBatchMatmul, {x, y}, out);
    CHECK(selected(g) == 0);  // MIGraphX dot does not broadcast the batch dims
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {4}), bg = fake::AddInt32Constant(g, {1}, {1}),
                 sz = fake::AddInt32Constant(g, {1}, {5}),
                 y = fake::AddTensor(g, {5});
    fake::AddOp(g, kLiteRtOpCodeTflSlice, {x, bg, sz}, y);
    CHECK(selected(g) == 0);  // runs past the end of the axis
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {3}), s = fake::AddInt32Constant(g, {1}, {4}),
                 y = fake::AddTensor(g, {4});
    fake::AddOp(g, kLiteRtOpCodeTflBroadcastTo, {x, s}, y);
    CHECK(selected(g) == 0);  // 3 does not broadcast to 4
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 4}), u = Input(g, {1, 2}), s = Input(g, {2}),
                 y = fake::AddTensor(g, {2, 4});
    s->type.element_type = kLiteRtElementTypeInt32;
    fake::AddOp(g, kLiteRtOpCodeTflDynamicUpdateSlice, {x, u, s}, y);
    CHECK(selected(g) == 0);  // two axes are partially updated
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 4}), u = Input(g, {2, 2}), s = Input(g, {3}),
                 y = fake::AddTensor(g, {2, 4});
    s->type.element_type = kLiteRtElementTypeInt32;
    fake::AddOp(g, kLiteRtOpCodeTflDynamicUpdateSlice, {x, u, s}, y);
    CHECK(selected(g) == 0);  // the start vector must have one entry per axis
  }
}

}  // namespace

// ---- int32, int64 and bool tensors
// -------------------------------------------------------------
//
// These are the index and mask computations in front of an LLM's attention
// (embedding lookup, position arithmetic, causal mask table lookups, the
// KV-cache start vector). The mock MIGraphX evaluates fp32 only, so these cases
// run on a real MIGraphX.

using Bytes = std::vector<uint8_t>;

size_t ElemBytes(LiteRtElementType t) {
  switch (t) {
    case kLiteRtElementTypeBool:
    case kLiteRtElementTypeInt8:
    case kLiteRtElementTypeUInt8:
      return 1;
    case kLiteRtElementTypeFloat16:
    case kLiteRtElementTypeBFloat16:
    case kLiteRtElementTypeInt16:
    case kLiteRtElementTypeUInt16:
      return 2;
    case kLiteRtElementTypeInt64:
    case kLiteRtElementTypeUInt64:
    case kLiteRtElementTypeFloat64:
      return 8;
    default:
      return 4;  // int32, uint32, float32
  }
}

// bf16 bits of `v`, rounded to nearest even.
uint16_t BfBits(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

float RoundBf16(float v) {
  const uint32_t bits = static_cast<uint32_t>(BfBits(v)) << 16;
  float r;
  std::memcpy(&r, &bits, 4);
  return r;
}

// The elements of `values`, converted to `type` (the values are small integers,
// or fractions for float; float to integer truncates like TFLite's CAST).
Bytes Encode(LiteRtElementType type, const Floats& values) {
  Bytes out(values.size() * ElemBytes(type));
  for (size_t i = 0; i < values.size(); ++i) {
    switch (type) {
      case kLiteRtElementTypeInt32: {
        const int32_t v = static_cast<int32_t>(values[i]);
        std::memcpy(&out[i * 4], &v, 4);
        break;
      }
      case kLiteRtElementTypeInt64: {
        const int64_t v = static_cast<int64_t>(values[i]);
        std::memcpy(&out[i * 8], &v, 8);
        break;
      }
      case kLiteRtElementTypeBool:
        out[i] = values[i] != 0.f ? 1 : 0;
        break;
      case kLiteRtElementTypeInt8:
        out[i] = static_cast<uint8_t>(static_cast<int8_t>(values[i]));
        break;
      case kLiteRtElementTypeUInt8:
        out[i] = static_cast<uint8_t>(values[i]);
        break;
      case kLiteRtElementTypeInt16:
      case kLiteRtElementTypeUInt16: {
        const uint16_t v =
            type == kLiteRtElementTypeInt16
                ? static_cast<uint16_t>(static_cast<int16_t>(values[i]))
                : static_cast<uint16_t>(values[i]);
        std::memcpy(&out[i * 2], &v, 2);
        break;
      }
      case kLiteRtElementTypeFloat16:
      case kLiteRtElementTypeBFloat16: {
        const uint16_t v = type == kLiteRtElementTypeBFloat16
                               ? BfBits(values[i])
                               : FloatToHalf(values[i]);
        std::memcpy(&out[i * 2], &v, 2);
        break;
      }
      case kLiteRtElementTypeUInt32: {
        const uint32_t v = static_cast<uint32_t>(values[i]);
        std::memcpy(&out[i * 4], &v, 4);
        break;
      }
      case kLiteRtElementTypeUInt64: {
        const uint64_t v = static_cast<uint64_t>(values[i]);
        std::memcpy(&out[i * 8], &v, 8);
        break;
      }
      case kLiteRtElementTypeFloat64: {
        const double v = values[i];
        std::memcpy(&out[i * 8], &v, 8);
        break;
      }
      default:
        std::memcpy(&out[i * 4], &values[i], 4);
        break;
    }
  }
  return out;
}

// Typed inputs travel through the float-typed test plumbing as raw bytes.
Floats Wire(LiteRtElementType type, const Floats& values) {
  const Bytes bytes = Encode(type, values);
  Floats f((bytes.size() + sizeof(float) - 1) / sizeof(float), 0.f);
  std::memcpy(f.data(), bytes.data(), bytes.size());
  return f;
}

LiteRtTensor TypedInput(LiteRtSubgraphT& g, LiteRtElementType type,
                        const Ints& dims) {
  LiteRtTensor t = fake::AddTypedTensor(g, type, dims);
  g.inputs.push_back(t);
  return t;
}

LiteRtTensor TypedConst(LiteRtSubgraphT& g, LiteRtElementType type,
                        const Ints& dims, const Floats& values) {
  const Bytes bytes = Encode(type, values);
  return fake::AddTypedConstant(g, type, dims, bytes.data(), bytes.size());
}

// Small non-negative integers as floats: 0..range-1.
Floats RandomInts(size_t n, uint32_t seed, int range, int offset = 0) {
  Floats v = Random(n, seed, 0.f, 0.999f);
  for (float& x : v)
    x = static_cast<float>(static_cast<int>(x * static_cast<float>(range)) +
                           offset);
  return v;
}

Ints BroadcastDims(const Ints& a, const Ints& b) {
  Ints od(std::max(a.size(), b.size()), 1);
  for (size_t i = 0; i < od.size(); ++i) {
    const int x = i < a.size() ? a[a.size() - 1 - i] : 1,
              y = i < b.size() ? b[b.size() - 1 - i] : 1;
    od[od.size() - 1 - i] = std::max(x, y);
  }
  return od;
}

void ExpectAll(const char* name, const Backend& b, LiteRtSubgraphT& g,
               const std::vector<Floats>& in, const std::vector<Floats>& want,
               float abs_tol = 1e-5f, float rel_tol = 2e-4f) {
  std::vector<Floats> out;
  bool ok = RunAmd(b, g, in, &out) && out.size() == want.size();
  for (size_t i = 0; ok && i < want.size(); ++i)
    ok = Close(out[i], want[i], abs_tol, rel_tol);
  if (!ok) {
    std::fprintf(stderr, "stage4 case FAILED: %s\n", name);
    for (size_t j = 0; j < out.size() && j < want.size(); ++j) {
      for (size_t i = 0; i < want[j].size() && i < 8; ++i) {
        std::fprintf(stderr, "  out%zu[%zu] got %g want %g\n", j, i,
                     i < out[j].size() ? out[j][i] : NAN, want[j][i]);
      }
    }
  }
  CHECK(ok);
}

void CaseCast(const Backend& b, const char* name, LiteRtElementType from,
              LiteRtElementType to, const Floats& values, const Floats& want,
              float tol = 1e-5f) {
  LiteRtSubgraphT g;
  const Ints d = {static_cast<int>(values.size())};
  LiteRtTensor x = TypedInput(g, from, d), y = fake::AddTypedTensor(g, to, d);
  fake::AddOp(g, kLiteRtOpCodeTflCast, {x}, y);
  g.outputs = {y};
  Expect(name, b, g, {Wire(from, values)}, want, tol, tol);
}

void CaseCompare(const Backend& b, const char* name, LiteRtOpCode code,
                 LiteRtElementType type, const Ints& ad, const Ints& bd,
                 bool b_const, uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints od = BroadcastDims(ad, bd);
  const Floats av = RandomInts(Count(ad), seed, 4, -1),
               bv = RandomInts(Count(bd), seed + 1, 4, -1);
  LiteRtTensor a = TypedInput(g, type, ad);
  LiteRtTensor c =
      b_const ? TypedConst(g, type, bd, bv) : TypedInput(g, type, bd);
  LiteRtTensor y = fake::AddTypedTensor(g, kLiteRtElementTypeBool, od);
  fake::AddOp(g, code, {a, c}, y);
  g.outputs = {y};
  Floats want(Count(od));
  for (size_t i = 0; i < want.size(); ++i) {
    const float x = At(av, ad, od, i), z = At(bv, bd, od, i);
    switch (code) {
      case kLiteRtOpCodeTflLess:
        want[i] = x < z;
        break;
      case kLiteRtOpCodeTflGreater:
        want[i] = x > z;
        break;
      case kLiteRtOpCodeTflEqual:
        want[i] = x == z;
        break;
      case kLiteRtOpCodeTflNotEqual:
        want[i] = x != z;
        break;
      case kLiteRtOpCodeTflLessEqual:
        want[i] = x <= z;
        break;
      default:
        want[i] = x >= z;
        break;
    }
  }
  std::vector<Floats> in = {Wire(type, av)};
  if (!b_const) in.push_back(Wire(type, bv));
  Expect(name, b, g, in, want);
}

void CaseLogicalAnd(const Backend& b, const char* name, const Ints& ad,
                    const Ints& bd, bool b_const, uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints od = BroadcastDims(ad, bd);
  const Floats av = RandomInts(Count(ad), seed, 2),
               bv = RandomInts(Count(bd), seed + 1, 2);
  LiteRtTensor a = TypedInput(g, kLiteRtElementTypeBool, ad);
  LiteRtTensor c = b_const ? TypedConst(g, kLiteRtElementTypeBool, bd, bv)
                           : TypedInput(g, kLiteRtElementTypeBool, bd);
  LiteRtTensor y = fake::AddTypedTensor(g, kLiteRtElementTypeBool, od);
  fake::AddOp(g, kLiteRtOpCodeTflLogicalAnd, {a, c}, y);
  g.outputs = {y};
  Floats want(Count(od));
  for (size_t i = 0; i < want.size(); ++i)
    want[i] = At(av, ad, od, i) != 0 && At(bv, bd, od, i) != 0;
  std::vector<Floats> in = {Wire(kLiteRtElementTypeBool, av)};
  if (!b_const) in.push_back(Wire(kLiteRtElementTypeBool, bv));
  Expect(name, b, g, in, want);
}

// x, y are runtime unless `y_const`; a rank-0 y (empty yd) is a scalar.
void CaseSelect(const Backend& b, const char* name, bool v2,
                LiteRtElementType type, const Ints& cd, const Ints& xd,
                const Ints& yd, bool y_const, uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints od = BroadcastDims(BroadcastDims(cd, xd), yd);
  const bool is_float = type == kLiteRtElementTypeFloat32;
  const Floats cv = RandomInts(Count(cd), seed, 2);
  const Floats xv = is_float ? Random(Count(xd), seed + 1)
                             : RandomInts(Count(xd), seed + 1, 50, -10);
  const Floats yv = is_float ? Random(Count(yd), seed + 2)
                             : RandomInts(Count(yd), seed + 2, 50, -10);
  LiteRtTensor c = TypedInput(g, kLiteRtElementTypeBool, cd),
               x = TypedInput(g, type, xd);
  LiteRtTensor y =
      y_const ? TypedConst(g, type, yd, yv) : TypedInput(g, type, yd);
  LiteRtTensor out = fake::AddTypedTensor(g, type, od);
  fake::AddOp(g, v2 ? kLiteRtOpCodeTflSelectV2 : kLiteRtOpCodeTflSelect,
              {c, x, y}, out);
  g.outputs = {out};
  Floats want(Count(od));
  for (size_t i = 0; i < want.size(); ++i) {
    want[i] = At(cv, cd, od, i) != 0 ? At(xv, xd, od, i) : At(yv, yd, od, i);
  }
  std::vector<Floats> in = {Wire(kLiteRtElementTypeBool, cv), Wire(type, xv)};
  if (!y_const) in.push_back(Wire(type, yv));
  Expect(name, b, g, in, want);
}

void CaseReduceAll(const Backend& b, const char* name, const Ints& xd,
                   const std::vector<int32_t>& axes, bool keep, uint32_t seed) {
  LiteRtSubgraphT g;
  const int rank = static_cast<int>(xd.size());
  std::vector<bool> reduced(xd.size(), false);
  for (int32_t a : axes)
    reduced[static_cast<size_t>(a < 0 ? a + rank : a)] = true;
  Ints od;
  for (size_t i = 0; i < xd.size(); ++i) {
    if (!reduced[i])
      od.push_back(xd[i]);
    else if (keep)
      od.push_back(1);
  }
  // Mostly true, so that "all" is sometimes true.
  Floats xv = RandomInts(Count(xd), seed, 8);
  for (float& v : xv) v = v != 0.f;
  LiteRtTensor x = TypedInput(g, kLiteRtElementTypeBool, xd);
  LiteRtTensor ax =
      fake::AddInt32Constant(g, {static_cast<int>(axes.size())}, axes);
  LiteRtTensor y = fake::AddTypedTensor(g, kLiteRtElementTypeBool, od);
  fake::OpOptions o;
  o.keep_dims = keep;
  fake::AddOp(g, kLiteRtOpCodeTflReduceAll, {x, ax}, y, o);
  g.outputs = {y};
  // The flat output index of every input element: the kept coordinates,
  // row-major.
  Floats want(Count(od), 1.f);
  const std::vector<size_t> xs = RowStrides(xd);
  for (size_t flat = 0; flat < xv.size(); ++flat) {
    size_t at = 0;
    for (size_t d = 0; d < xd.size(); ++d) {
      if (reduced[d]) continue;
      at = at * static_cast<size_t>(xd[d]) +
           (flat / xs[d]) % static_cast<size_t>(xd[d]);
    }
    if (xv[flat] == 0.f) want[at] = 0.f;
  }
  Expect(name, b, g, {Wire(kLiteRtElementTypeBool, xv)}, want);
}

// params is runtime unless `params_const`. Indices are random but in range.
void CaseGatherNd(const Backend& b, const char* name, const Ints& pd,
                  const Ints& id, LiteRtElementType index_type,
                  bool params_const, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t k = static_cast<size_t>(id.back());
  Ints od(id.begin(), id.end() - 1);
  od.insert(od.end(), pd.begin() + static_cast<long>(k), pd.end());
  const Floats pv = Random(Count(pd), seed);
  Floats iv = RandomInts(Count(id), seed + 1, 1);
  for (size_t i = 0; i < iv.size(); ++i)
    iv[i] = static_cast<float>((i * 7 + seed) % static_cast<size_t>(pd[i % k]));
  LiteRtTensor p = params_const ? fake::AddConstant(g, pd, pv) : Input(g, pd);
  LiteRtTensor idx = TypedInput(g, index_type, id), y = fake::AddTensor(g, od);
  fake::AddOp(g, kLiteRtOpCodeTflGatherNd, {p, idx}, y);
  g.outputs = {y};
  const std::vector<size_t> ps = RowStrides(pd);
  size_t slice = 1;
  for (size_t d = k; d < pd.size(); ++d) slice *= static_cast<size_t>(pd[d]);
  const size_t rows = iv.size() / k;
  Floats want(rows * slice);
  for (size_t r = 0; r < rows; ++r) {
    size_t base = 0;
    for (size_t j = 0; j < k; ++j)
      base += static_cast<size_t>(iv[r * k + j]) * ps[j];
    for (size_t e = 0; e < slice; ++e) want[r * slice + e] = pv[base + e];
  }
  std::vector<Floats> in;
  if (!params_const) in.push_back(pv);
  in.push_back(Wire(index_type, iv));
  Expect(name, b, g, in, want);
}

void CaseEmbeddingLookup(const Backend& b, const char* name, int rows, int cols,
                         const Ints& ids_dims, uint32_t seed) {
  LiteRtSubgraphT g;
  const Floats table =
      Random(static_cast<size_t>(rows) * static_cast<size_t>(cols), seed);
  Floats ids = RandomInts(Count(ids_dims), seed + 1, rows);
  Ints od = ids_dims;
  od.push_back(cols);
  LiteRtTensor idt = TypedInput(g, kLiteRtElementTypeInt32, ids_dims),
               y = fake::AddTensor(g, od);
  fake::AddOp(g, kLiteRtOpCodeTflEmbeddingLookup,
              {idt, fake::AddConstant(g, {rows, cols}, table)}, y);
  g.outputs = {y};
  Floats want(ids.size() * static_cast<size_t>(cols));
  for (size_t i = 0; i < ids.size(); ++i) {
    for (int c = 0; c < cols; ++c) {
      want[i * static_cast<size_t>(cols) + static_cast<size_t>(c)] =
          table[static_cast<size_t>(ids[i]) * static_cast<size_t>(cols) +
                static_cast<size_t>(c)];
    }
  }
  Expect(name, b, g, {Wire(kLiteRtElementTypeInt32, ids)}, want);
}

// `runtime[i]` selects a runtime input; otherwise the part is a constant. A
// part is rank-0 when `part` is empty (scalars packed into a vector).
void CasePack(const Backend& b, const char* name, LiteRtElementType type,
              const Ints& part, int n, int axis,
              const std::vector<bool>& runtime, uint32_t seed) {
  LiteRtSubgraphT g;
  const int rank = static_cast<int>(part.size()) + 1;
  const int a = axis < 0 ? axis + rank : axis;
  Ints od = part;
  od.insert(od.begin() + a, n);
  std::vector<Floats> values;
  std::vector<LiteRtTensor> inputs;
  std::vector<Floats> wire;
  for (int i = 0; i < n; ++i) {
    values.push_back(
        type == kLiteRtElementTypeFloat32
            ? Random(Count(part), seed + static_cast<uint32_t>(i))
            : RandomInts(Count(part), seed + static_cast<uint32_t>(i), 90, 1));
    if (runtime[static_cast<size_t>(i)]) {
      inputs.push_back(TypedInput(g, type, part));
      wire.push_back(Wire(type, values.back()));
    } else {
      inputs.push_back(TypedConst(g, type, part, values.back()));
    }
  }
  LiteRtTensor y = fake::AddTypedTensor(g, type, od);
  fake::OpOptions o;
  o.axis = axis;
  fake::AddOp(g, kLiteRtOpCodeTflPack, inputs, y, o);
  g.outputs = {y};
  Floats want(Count(od));
  const std::vector<size_t> os = RowStrides(od);
  for (size_t flat = 0; flat < want.size(); ++flat) {
    const size_t which =
        (flat / os[static_cast<size_t>(a)]) % static_cast<size_t>(n);
    size_t src = 0, stride = 1;
    for (int d = rank - 1; d >= 0;
         --d) {  // input coordinates: output coordinates without axis a
      if (d == a) continue;
      src += ((flat / os[static_cast<size_t>(d)]) %
              static_cast<size_t>(od[static_cast<size_t>(d)])) *
             stride;
      stride *= static_cast<size_t>(od[static_cast<size_t>(d)]);
    }
    want[flat] = values[which][src];
  }
  Expect(name, b, g, wire, want);
}

void CaseIntBinary(const Backend& b, const char* name, LiteRtOpCode code,
                   const Ints& ad, const Ints& bd, bool b_const,
                   uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints od = BroadcastDims(ad, bd);
  const Floats av = RandomInts(Count(ad), seed, 20, -10),
               bv = RandomInts(Count(bd), seed + 1, 20, -10);
  LiteRtTensor a = TypedInput(g, kLiteRtElementTypeInt32, ad);
  LiteRtTensor c = b_const ? TypedConst(g, kLiteRtElementTypeInt32, bd, bv)
                           : TypedInput(g, kLiteRtElementTypeInt32, bd);
  LiteRtTensor y = fake::AddTypedTensor(g, kLiteRtElementTypeInt32, od);
  fake::AddOp(g, code, {a, c}, y);
  g.outputs = {y};
  Floats want(Count(od));
  for (size_t i = 0; i < want.size(); ++i) {
    const float x = At(av, ad, od, i), z = At(bv, bd, od, i);
    want[i] = code == kLiteRtOpCodeTflAdd       ? x + z
              : code == kLiteRtOpCodeTflSub     ? x - z
              : code == kLiteRtOpCodeTflMul     ? x * z
              : code == kLiteRtOpCodeTflMaximum ? std::fmax(x, z)
                                                : std::fmin(x, z);
  }
  std::vector<Floats> in = {Wire(kLiteRtElementTypeInt32, av)};
  if (!b_const) in.push_back(Wire(kLiteRtElementTypeInt32, bv));
  Expect(name, b, g, in, want);
}

// RESHAPE, SQUEEZE or EXPAND_DIMS of a typed tensor; an empty `od` is a rank-0
// result.
void CaseTypedReshape(const Backend& b, const char* name,
                      LiteRtElementType type, const Ints& xd, const Ints& od,
                      uint32_t seed,
                      LiteRtOpCode code = kLiteRtOpCodeTflReshape) {
  LiteRtSubgraphT g;
  LiteRtTensor x = TypedInput(g, type, xd),
               y = fake::AddTypedTensor(g, type, od);
  std::vector<LiteRtTensor> in = {x};
  if (code == kLiteRtOpCodeTflExpandDims)
    in.push_back(fake::AddInt32Constant(g, {1}, {1}));
  fake::AddOp(g, code, in, y);
  g.outputs = {y};
  const Floats xv = type == kLiteRtElementTypeBool
                        ? RandomInts(Count(xd), seed, 2)
                        : RandomInts(Count(xd), seed, 90, 1);
  Expect(name, b, g, {Wire(type, xv)}, xv);
}

void CaseTypedSlice(const Backend& b, const char* name, LiteRtElementType type,
                    int n, int begin, int size, uint32_t seed) {
  LiteRtSubgraphT g;
  LiteRtTensor x = TypedInput(g, type, {n}),
               y = fake::AddTypedTensor(g, type, {size});
  fake::AddOp(g, kLiteRtOpCodeTflSlice,
              {x, fake::AddInt32Constant(g, {1}, {begin}),
               fake::AddInt32Constant(g, {1}, {size})},
              y);
  g.outputs = {y};
  const Floats xv = type == kLiteRtElementTypeBool
                        ? RandomInts(static_cast<size_t>(n), seed, 2)
                        : RandomInts(static_cast<size_t>(n), seed, 90, 1);
  Expect(name, b, g, {Wire(type, xv)},
         Floats(xv.begin() + begin, xv.begin() + begin + size));
}

// The chain in front of Qwen2.5's attention, with the same ops and element
// types: a position vector becomes a wrapped index, a causal-mask table row and
// a KV-cache start vector.
void CaseQwenSetupChain(const Backend& b, const char* name,
                        const std::vector<int32_t>& pos, uint32_t seed) {
  constexpr int kLen = 8, kWidth = 5, kHeads = 2, kDim = 3;
  const int n = static_cast<int>(pos.size());
  LiteRtSubgraphT g;
  const LiteRtElementType kI32 = kLiteRtElementTypeInt32,
                          kI64 = kLiteRtElementTypeInt64,
                          kBool = kLiteRtElementTypeBool;
  const Floats table =
      Random(static_cast<size_t>(kLen) * kWidth, seed, -1.f, 0.f);
  const Floats cache =
      Random(static_cast<size_t>(kLen) * kHeads * kDim, seed + 1);
  const Floats update = Random(static_cast<size_t>(kHeads) * kDim, seed + 2);

  LiteRtTensor p = TypedInput(g, kI32, {n});
  LiteRtTensor cache_in = Input(g, {1, kLen, kHeads, kDim}),
               update_in = Input(g, {1, 1, kHeads, kDim});
  LiteRtTensor negative = fake::AddTypedTensor(g, kBool, {n});
  fake::AddOp(g, kLiteRtOpCodeTflLess, {p, TypedConst(g, kI32, {}, {0.f})},
              negative);
  LiteRtTensor wrapped = fake::AddTypedTensor(g, kI32, {n});
  fake::AddOp(g, kLiteRtOpCodeTflAdd,
              {p, TypedConst(g, kI32, {}, {static_cast<float>(kLen)})},
              wrapped);
  LiteRtTensor fixed = fake::AddTypedTensor(g, kI32, {n});
  fake::AddOp(g, kLiteRtOpCodeTflSelect, {negative, wrapped, p}, fixed);
  LiteRtTensor column = fake::AddTypedTensor(g, kI32, {n, 1});
  fake::AddOp(g, kLiteRtOpCodeTflReshape, {fixed}, column);
  LiteRtTensor index = fake::AddTypedTensor(g, kI64, {n, 1});
  fake::AddOp(g, kLiteRtOpCodeTflCast, {column}, index);
  LiteRtTensor above = fake::AddTypedTensor(g, kBool, {n, 1}),
               below = fake::AddTypedTensor(g, kBool, {n, 1});
  fake::AddOp(g, kLiteRtOpCodeTflGreaterEqual,
              {index, TypedConst(g, kI64, {}, {0.f})}, above);
  fake::AddOp(g, kLiteRtOpCodeTflLessEqual,
              {index, TypedConst(g, kI64, {}, {static_cast<float>(kLen - 1)})},
              below);
  LiteRtTensor inside = fake::AddTypedTensor(g, kBool, {n, 1});
  fake::AddOp(g, kLiteRtOpCodeTflLogicalAnd, {above, below}, inside);
  LiteRtTensor valid = fake::AddTypedTensor(g, kBool, {n});
  fake::OpOptions reduce;
  reduce.keep_dims = false;
  fake::AddOp(g, kLiteRtOpCodeTflReduceAll,
              {inside, fake::AddInt32Constant(g, {1}, {1})}, valid, reduce);
  LiteRtTensor row = fake::AddTensor(g, {n, 1, 1, kWidth});
  fake::AddOp(g, kLiteRtOpCodeTflGatherNd,
              {fake::AddConstant(g, {kLen, 1, 1, kWidth}, table), index}, row);
  LiteRtTensor valid4 = fake::AddTypedTensor(g, kBool, {n, 1, 1, 1});
  fake::AddOp(g, kLiteRtOpCodeTflReshape, {valid}, valid4);
  LiteRtTensor masked = fake::AddTensor(g, {n, 1, 1, kWidth});
  fake::AddOp(g, kLiteRtOpCodeTflSelectV2,
              {valid4, row, fake::AddConstant(g, {}, {-1e9f})}, masked);

  // The start vector of the cache update: [0, fixed[0], 0, 0] from rank-0
  // scalars. Taking it from the wrapped position keeps both results in one
  // partition, as in the real graph.
  LiteRtTensor first = fake::AddTypedTensor(g, kI32, {1});
  fake::AddOp(g, kLiteRtOpCodeTflSlice,
              {fixed, fake::AddInt32Constant(g, {1}, {0}),
               fake::AddInt32Constant(g, {1}, {1})},
              first);
  LiteRtTensor scalar = fake::AddTypedTensor(g, kI32, {});
  fake::AddOp(g, kLiteRtOpCodeTflReshape, {first}, scalar);
  LiteRtTensor start = fake::AddTypedTensor(g, kI32, {4});
  LiteRtTensor zero = TypedConst(g, kI32, {}, {0.f});
  fake::OpOptions pack;
  pack.axis = 0;
  fake::AddOp(g, kLiteRtOpCodeTflPack, {zero, scalar, zero, zero}, start, pack);
  LiteRtTensor updated = fake::AddTensor(g, {1, kLen, kHeads, kDim});
  fake::AddOp(g, kLiteRtOpCodeTflDynamicUpdateSlice,
              {cache_in, update_in, start}, updated);
  g.outputs = {masked, updated};

  Floats want_masked(static_cast<size_t>(n) * kWidth), want_cache = cache;
  for (int i = 0; i < n; ++i) {
    const int fixed_i = pos[static_cast<size_t>(i)] < 0
                            ? pos[static_cast<size_t>(i)] + kLen
                            : pos[static_cast<size_t>(i)];
    for (int w = 0; w < kWidth; ++w) {
      want_masked[static_cast<size_t>(i * kWidth + w)] =
          table[static_cast<size_t>(fixed_i * kWidth + w)];
    }
  }
  const int at = pos[0] < 0 ? pos[0] + kLen : pos[0];
  for (int k = 0; k < kHeads * kDim; ++k)
    want_cache[static_cast<size_t>(at * kHeads * kDim + k)] =
        update[static_cast<size_t>(k)];
  ExpectAll(name, b, g,
            {Wire(kI32, Floats(pos.begin(), pos.end())), cache, update},
            {want_masked, want_cache});
}

void CaseTyped(const Backend& b) {
  const LiteRtElementType kF32 = kLiteRtElementTypeFloat32,
                          kI32 = kLiteRtElementTypeInt32,
                          kI64 = kLiteRtElementTypeInt64,
                          kBool = kLiteRtElementTypeBool,
                          kF16 = kLiteRtElementTypeFloat16;

  CaseUnary(b, "sin", kLiteRtOpCodeTflSin, 300);
  CaseUnary(b, "cos", kLiteRtOpCodeTflCos, 301);

  CaseCast(b, "cast f32 to i32 truncates", kF32, kI32,
           {1.7f, -1.7f, 0.2f, -0.2f, 300.9f, 5.f}, {1, -1, 0, 0, 300, 5});
  CaseCast(b, "cast i32 to f32", kI32, kF32, {-3, 0, 7, 100000},
           {-3, 0, 7, 100000});
  CaseCast(b, "cast i32 to i64", kI32, kI64, {-5, 0, 1 << 20, 7},
           {-5, 0, 1 << 20, 7});
  CaseCast(b, "cast i64 to i32", kI64, kI32, {-5, 0, 1 << 20, 7},
           {-5, 0, 1 << 20, 7});
  CaseCast(b, "cast i64 to f32", kI64, kF32, {-9, 4}, {-9, 4});
  CaseCast(b, "cast f32 to i64", kF32, kI64, {2.9f, -2.9f}, {2, -2});
  CaseCast(b, "cast f32 to bool", kF32, kBool, {0.f, 0.5f, -2.f, 0.f},
           {0, 1, 1, 0});
  CaseCast(b, "cast i32 to bool", kI32, kBool, {0, 3, -1, 0}, {0, 1, 1, 0});
  CaseCast(b, "cast bool to f32", kBool, kF32, {1, 0, 1}, {1, 0, 1});
  CaseCast(b, "cast bool to i32", kBool, kI32, {1, 0, 1}, {1, 0, 1});
  CaseCast(b, "cast f32 to f16", kF32, kF16, {0.5f, -1.25f, 3.f},
           {0.5f, -1.25f, 3.f}, 1e-3f);

  const LiteRtOpCode compares[] = {
      kLiteRtOpCodeTflLess,      kLiteRtOpCodeTflGreater,
      kLiteRtOpCodeTflEqual,     kLiteRtOpCodeTflNotEqual,
      kLiteRtOpCodeTflLessEqual, kLiteRtOpCodeTflGreaterEqual};
  const char* compare_names[] = {"less",      "greater",    "equal",
                                 "not equal", "less equal", "greater equal"};
  const LiteRtElementType compare_types[] = {kF32, kI32, kI64};
  const char* type_names[] = {"f32", "i32", "i64"};
  uint32_t seed = 310;
  for (size_t c = 0; c < 6; ++c) {
    for (size_t t = 0; t < 3; ++t) {
      const std::string base =
          std::string(compare_names[c]) + " " + type_names[t];
      CaseCompare(b, (base + " same shape").c_str(), compares[c],
                  compare_types[t], {3, 4}, {3, 4}, false, seed++);
      CaseCompare(b, (base + " rank-0 constant").c_str(), compares[c],
                  compare_types[t], {5, 1}, {}, true, seed++);
      CaseCompare(b, (base + " row broadcast").c_str(), compares[c],
                  compare_types[t], {2, 3, 4}, {4}, true, seed++);
    }
  }
  CaseLogicalAnd(b, "logical and", {3, 4}, {3, 4}, false, 400);
  CaseLogicalAnd(b, "logical and broadcast constant", {3, 4}, {4}, true, 401);

  CaseSelect(b, "select f32", false, kF32, {2, 3}, {2, 3}, {2, 3}, false, 410);
  CaseSelect(b, "select i32", false, kI32, {5}, {5}, {5}, false, 411);
  CaseSelect(b, "select v2 scalar constant", true, kF32, {2, 1, 1, 1},
             {2, 1, 1, 6}, {}, true, 412);
  CaseSelect(b, "select v2 broadcast condition", true, kF32, {2, 1, 3},
             {2, 4, 3}, {2, 4, 3}, false, 413);
  CaseSelect(b, "select v2 i32 scalars", true, kI32, {4}, {}, {}, true, 414);

  CaseReduceAll(b, "reduce all middle axis", {2, 3, 4}, {1}, false, 420);
  CaseReduceAll(b, "reduce all keep dims", {2, 3, 4}, {0, 2}, true, 421);
  CaseReduceAll(b, "reduce all negative axis", {3, 5}, {-1}, false, 422);
  CaseReduceAll(b, "reduce all last axis of mask", {6, 1}, {1}, false, 423);

  CaseGatherNd(b, "gather nd i64 rows", {5, 2, 3}, {4, 1}, kI64, false, 430);
  CaseGatherNd(b, "gather nd i32 two coords", {4, 5, 3}, {2, 2}, kI32, false,
               431);
  CaseGatherNd(b, "gather nd i64 const table", {8, 1, 1, 6}, {3, 1}, kI64, true,
               432);
  CaseGatherNd(b, "gather nd large const table", {64, 1, 1, 96}, {5, 1}, kI64,
               true, 433);

  CaseEmbeddingLookup(b, "embedding lookup", 10, 6, {3}, 440);
  CaseEmbeddingLookup(b, "embedding lookup rank 2 ids", 7, 4, {2, 3}, 441);
  CaseEmbeddingLookup(b, "embedding lookup large table", 64, 128, {5},
                      442);  // 32 KB: a shared weight

  CasePack(b, "pack rank-0 i32 with a runtime scalar", kI32, {}, 4, 0,
           {false, true, false, false}, 450);
  CasePack(b, "pack vectors axis 1", kF32, {2, 3}, 3, 1, {true, true, true},
           452);
  CasePack(b, "pack vectors last axis", kF32, {2, 3}, 2, -1, {true, false},
           453);
  CasePack(b, "pack i32 vectors axis 0", kI32, {3}, 2, 0, {true, true}, 454);
  CasePack(b, "pack single input", kI32, {}, 1, 0, {true}, 455);

  CaseIntBinary(b, "add i32 rank-0 constant", kLiteRtOpCodeTflAdd, {4}, {},
                true, 460);
  CaseIntBinary(b, "sub i32 broadcast", kLiteRtOpCodeTflSub, {2, 3}, {3}, false,
                461);
  CaseIntBinary(b, "mul i32", kLiteRtOpCodeTflMul, {2, 3}, {2, 3}, false, 462);
  CaseIntBinary(b, "maximum i32", kLiteRtOpCodeTflMaximum, {2, 3}, {}, true,
                463);
  CaseIntBinary(b, "minimum i32", kLiteRtOpCodeTflMinimum, {6}, {6}, false,
                464);

  CaseTypedReshape(b, "reshape i32 to vector", kI32, {1, 1}, {1}, 470);
  CaseTypedReshape(b, "reshape i32 to rank 0", kI32, {1}, {}, 471);
  CaseTypedReshape(b, "reshape i32 from rank 0", kI32, {}, {1, 1, 1}, 472);
  CaseTypedReshape(b, "reshape bool", kBool, {5}, {5, 1, 1, 1}, 473);
  CaseTypedReshape(b, "reshape i64", kI64, {2, 3}, {6}, 474);
  CaseTypedReshape(b, "squeeze i32", kI32, {2, 1, 3}, {2, 3}, 475,
                   kLiteRtOpCodeTflSqueeze);
  CaseTypedReshape(b, "expand dims bool", kBool, {2, 3}, {2, 1, 3}, 476,
                   kLiteRtOpCodeTflExpandDims);
  CaseTypedSlice(b, "slice i32", kI32, 8, 2, 3, 480);
  CaseTypedSlice(b, "slice bool", kBool, 8, 0, 4, 481);

  CaseQwenSetupChain(b, "qwen setup chain decode", {3}, 490);
  CaseQwenSetupChain(b, "qwen setup chain decode negative position", {-2}, 491);
  CaseQwenSetupChain(b, "qwen setup chain prefill", {0, 1, 2, 3, 4, 5}, 492);
  CaseQwenSetupChain(b, "qwen setup chain prefill wraps", {6, -1, 2}, 493);
}

// ---- Ops of the op-coverage port. Most use element types or operators that
// the mock does not evaluate, so they run on a real MIGraphX like CaseTyped.
// Cases taken from the original plugin's op tests keep its tolerance: 1e-3
// absolute plus 1e-4 relative. ----

using Unary = std::function<float(float)>;
using Binary = std::function<float(float, float)>;

constexpr float kPortAbs = 1e-3f, kPortRel = 1e-4f;
constexpr LiteRtElementType kF32 = kLiteRtElementTypeFloat32,
                            kI32 = kLiteRtElementTypeInt32,
                            kI64 = kLiteRtElementTypeInt64,
                            kBool = kLiteRtElementTypeBool;

Ints Coords(size_t flat, const Ints& d) {
  Ints c(d.size());
  for (size_t i = d.size(); i-- > 0;) {
    c[i] = static_cast<int>(flat % static_cast<size_t>(d[i]));
    flat /= static_cast<size_t>(d[i]);
  }
  return c;
}

size_t Flat(const Ints& c, const Ints& d) {
  size_t f = 0;
  for (size_t i = 0; i < d.size(); ++i)
    f = f * static_cast<size_t>(d[i]) + static_cast<size_t>(c[i]);
  return f;
}

LiteRtTensor Int32Vector(LiteRtSubgraphT& g, const std::vector<int32_t>& v) {
  return fake::AddInt32Constant(g, {static_cast<int>(v.size())}, v);
}

// One op on one input; the output has the input's shape and type.
void CaseMap(const Backend& b, const char* name, LiteRtOpCode code,
             LiteRtElementType type, const Ints& d, const Floats& x,
             const Unary& ref, const fake::OpOptions& o = {},
             float abs_tol = kPortAbs, float rel_tol = kPortRel) {
  LiteRtSubgraphT g;
  LiteRtTensor in = TypedInput(g, type, d),
               y = fake::AddTypedTensor(g, type, d);
  fake::AddOp(g, code, {in}, y, o);
  g.outputs = {y};
  Floats want(x.size());
  for (size_t i = 0; i < x.size(); ++i) want[i] = ref(x[i]);
  Expect(name, b, g, {Wire(type, x)}, want, abs_tol, rel_tol);
}

// One op on two broadcast operands; the second is a constant when `b_const`.
void CaseZip(const Backend& b, const char* name, LiteRtOpCode code,
             LiteRtElementType type, const Ints& ad, const Ints& bd,
             bool b_const, const Floats& av, const Floats& bv,
             const Binary& ref, LiteRtElementType out_type,
             float abs_tol = kPortAbs, float rel_tol = kPortRel) {
  LiteRtSubgraphT g;
  const Ints od = BroadcastDims(ad, bd);
  LiteRtTensor a = TypedInput(g, type, ad);
  LiteRtTensor c =
      b_const ? TypedConst(g, type, bd, bv) : TypedInput(g, type, bd);
  LiteRtTensor y = fake::AddTypedTensor(g, out_type, od);
  fake::AddOp(g, code, {a, c}, y);
  g.outputs = {y};
  Floats want(Count(od));
  for (size_t i = 0; i < want.size(); ++i)
    want[i] = ref(At(av, ad, od, i), At(bv, bd, od, i));
  std::vector<Floats> in = {Wire(type, av)};
  if (!b_const) in.push_back(Wire(type, bv));
  Expect(name, b, g, in, want, abs_tol, rel_tol);
}

float FloorModRef(float x, float y) {
  const float t = std::fmod(x, y);
  return (t != 0.f && ((y < 0.f) != (t < 0.f))) ? t + y : t;
}

// Integer FLOOR_DIV and FLOOR_MOD; a zero divisor gives 0 (TFLite fails the run
// there).
float IntFloorRef(bool div, float x, float y) {
  const long long a = static_cast<long long>(x), c = static_cast<long long>(y);
  if (c == 0) return 0.f;
  long long m = a % c;
  if (m != 0 && ((m < 0) != (c < 0))) m += c;
  return static_cast<float>(div ? (a - m) / c : m);
}

void CaseAddN(const Backend& b, const char* name, LiteRtElementType type,
              const Ints& d, int n, uint32_t seed) {
  LiteRtSubgraphT g;
  std::vector<LiteRtTensor> ins;
  std::vector<Floats> values;
  Floats want(Count(d), 0.f);
  for (int k = 0; k < n; ++k) {
    ins.push_back(TypedInput(g, type, d));
    const Floats v = type == kI32 ? RandomInts(Count(d), seed + k, 100, -50)
                                  : Random(Count(d), seed + k);
    for (size_t i = 0; i < v.size(); ++i) want[i] += v[i];
    values.push_back(Wire(type, v));
  }
  LiteRtTensor y = fake::AddTypedTensor(g, type, d);
  fake::AddOp(g, kLiteRtOpCodeTflAddN, ins, y);
  g.outputs = {y};
  Expect(name, b, g, values, want, kPortAbs, kPortRel);
}

void CasePrelu(const Backend& b, const char* name, const Ints& xd,
               const Ints& ad, bool alpha_const, uint32_t seed) {
  LiteRtSubgraphT g;
  const Floats xv = Random(Count(xd), seed, -3.f, 3.f),
               av = Random(Count(ad), seed + 1, 0.f, 0.5f);
  LiteRtTensor x = Input(g, xd),
               a = alpha_const ? fake::AddConstant(g, ad, av) : Input(g, ad);
  LiteRtTensor y = fake::AddTensor(g, xd);
  fake::AddOp(g, kLiteRtOpCodeTflPrelu, {x, a}, y);
  g.outputs = {y};
  Floats want(xv.size());
  for (size_t i = 0; i < want.size(); ++i)
    want[i] = xv[i] >= 0.f ? xv[i] : xv[i] * At(av, ad, xd, i);
  std::vector<Floats> in = {xv};
  if (!alpha_const) in.push_back(av);
  Expect(name, b, g, in, want, kPortAbs, kPortRel);
}

void CaseLogSoftmax(const Backend& b, const char* name, int rows, int cols,
                    uint32_t seed) {
  LiteRtSubgraphT g;
  const Floats x = Random(static_cast<size_t>(rows) * cols, seed, -4.f, 4.f);
  LiteRtTensor in = Input(g, {rows, cols}),
               y = fake::AddTensor(g, {rows, cols});
  fake::AddOp(g, kLiteRtOpCodeTflLogSoftmax, {in}, y);
  g.outputs = {y};
  Floats want = RefSoftmax(x, rows, cols);
  for (float& v : want) v = std::log(v);
  Expect(name, b, g, {x}, want, kPortAbs, kPortRel);
}

// out = x / max(|x|, 1e-6) over the last axis. A `scale` below 1 multiplies the
// input first (as the original's floor case did), so that the floor decides the
// result.
void CaseL2Norm(const Backend& b, const char* name, const Ints& d, float scale,
                uint32_t seed) {
  LiteRtSubgraphT g;
  const Floats x = Random(Count(d), seed, -2.f, 2.f);
  LiteRtTensor in = Input(g, d), y = fake::AddTensor(g, d);
  if (scale != 1.f) {
    LiteRtTensor scaled = fake::AddTensor(g, d);
    fake::AddOp(g, kLiteRtOpCodeTflMul,
                {in, fake::AddConstant(g, {1}, {scale})}, scaled);
    in = scaled;
  }
  fake::AddOp(g, kLiteRtOpCodeTflL2Normalization, {in}, y);
  g.outputs = {y};
  const size_t cols = static_cast<size_t>(d.back());
  Floats want(x.size());
  for (size_t r = 0; r < x.size() / cols; ++r) {
    double sum = 0;
    for (size_t k = 0; k < cols; ++k)
      sum += static_cast<double>(x[r * cols + k] * scale) *
             (x[r * cols + k] * scale);
    const double norm = std::max(std::sqrt(sum), 1e-6);
    for (size_t k = 0; k < cols; ++k)
      want[r * cols + k] = static_cast<float>(x[r * cols + k] * scale / norm);
  }
  Expect(name, b, g, {x}, want, 1e-6f, kPortRel);
}

void CaseZerosLike(const Backend& b, const char* name, LiteRtElementType type,
                   bool then_add, uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints d = {2, 3};
  const Floats x = type == kI32 ? RandomInts(6, seed, 10, -5) : Random(6, seed);
  LiteRtTensor in = TypedInput(g, type, d),
               z = fake::AddTypedTensor(g, type, d);
  fake::AddOp(g, kLiteRtOpCodeTflZerosLike, {in}, z);
  g.outputs = {z};
  Floats want(6, 0.f);
  if (then_add) {  // x + zeros must stay a real add
    LiteRtTensor y = fake::AddTypedTensor(g, type, d);
    fake::AddOp(g, kLiteRtOpCodeTflAdd, {z, in}, y);
    g.outputs = {y};
    want = x;
  }
  Expect(name, b, g, {Wire(type, x)}, want);
}

// FILL of a [3, 4] tensor. With `follow` the result feeds ADD (or MUL) with an
// input; a runtime value is a scalar input.
void CaseFill(const Backend& b, const char* name, LiteRtElementType type,
              float value, bool runtime_value, LiteRtOpCode follow,
              uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints d = {3, 4};
  LiteRtTensor v = runtime_value ? TypedInput(g, type, {})
                                 : TypedConst(g, type, {}, {value});
  LiteRtTensor f = fake::AddTypedTensor(g, type, d);
  fake::AddOp(g, kLiteRtOpCodeTflFill, {Int32Vector(g, {3, 4}), v}, f);
  g.outputs = {f};
  std::vector<Floats> in;
  if (runtime_value) in.push_back(Wire(type, {value}));
  Floats want(12, value);
  if (follow != kLiteRtOpCodeTflCustom) {
    if (type != kF32) {
      LiteRtTensor cast = fake::AddTensor(g, d);
      fake::AddOp(g, kLiteRtOpCodeTflCast, {f}, cast);
      f = cast;
    }
    const Floats x = Random(12, seed);
    LiteRtTensor y = fake::AddTensor(g, d);
    fake::AddOp(g, follow, {f, Input(g, d)}, y);
    g.outputs = {y};
    in.push_back(x);
    for (size_t i = 0; i < 12; ++i)
      want[i] = follow == kLiteRtOpCodeTflAdd ? value + x[i] : value * x[i];
  }
  Expect(name, b, g, in, want);
}

void CaseShape(const Backend& b, const char* name, LiteRtElementType out_type,
               bool then_add, uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints d = {2, 3, 4};
  LiteRtTensor x = Input(g, d), s = fake::AddTypedTensor(g, out_type, {3});
  fake::AddOp(g, kLiteRtOpCodeTflShape, {x}, s);
  g.outputs = {s};
  std::vector<Floats> in = {Random(24, seed)};
  Floats want = {2, 3, 4};
  if (then_add) {
    LiteRtTensor cast = fake::AddTensor(g, {3}), y = fake::AddTensor(g, {3});
    fake::AddOp(g, kLiteRtOpCodeTflCast, {s}, cast);
    fake::AddOp(g, kLiteRtOpCodeTflAdd, {cast, Input(g, {3})}, y);
    g.outputs = {y};
    const Floats z = Random(3, seed + 1);
    in.push_back(z);
    for (size_t i = 0; i < 3; ++i) want[i] += z[i];
  }
  Expect(name, b, g, in, want);
}

// RANGE of constants, plus an input (cast to float first for int32) when
// `then_add`.
void CaseRange(const Backend& b, const char* name, LiteRtElementType type,
               float start, float limit, float delta, const Floats& values,
               bool then_add, uint32_t seed) {
  LiteRtSubgraphT g;
  const int n = static_cast<int>(values.size());
  LiteRtTensor r = fake::AddTypedTensor(g, type, {n});
  fake::AddOp(
      g, kLiteRtOpCodeTflRange,
      {TypedConst(g, type, {}, {start}), TypedConst(g, type, {}, {limit}),
       TypedConst(g, type, {}, {delta})},
      r);
  g.outputs = {r};
  std::vector<Floats> in;
  Floats want = values;
  if (then_add) {
    if (type != kF32) {
      LiteRtTensor cast = fake::AddTensor(g, {n});
      fake::AddOp(g, kLiteRtOpCodeTflCast, {r}, cast);
      r = cast;
    }
    const Floats x = Random(static_cast<size_t>(n), seed);
    LiteRtTensor y = fake::AddTensor(g, {n});
    fake::AddOp(g, kLiteRtOpCodeTflAdd, {r, Input(g, {n})}, y);
    g.outputs = {y};
    in.push_back(x);
    for (int i = 0; i < n; ++i) want[i] += x[i];
  }
  Expect(name, b, g, in, want);
}

void CaseReduce(const Backend& b, const char* name, LiteRtOpCode code,
                LiteRtElementType type, const Ints& d,
                const std::vector<int32_t>& axes, bool keep, const Floats& x,
                float init, const Binary& f) {
  LiteRtSubgraphT g;
  std::vector<bool> reduced(d.size(), false);
  for (int32_t a : axes)
    reduced[a < 0 ? a + static_cast<int>(d.size()) : a] = true;
  Ints kept = d, od;
  for (size_t i = 0; i < d.size(); ++i) {
    if (reduced[i]) kept[i] = 1;
    if (!reduced[i] || keep) od.push_back(kept[i]);
  }
  LiteRtTensor in = TypedInput(g, type, d),
               y = fake::AddTypedTensor(g, type, od);
  fake::OpOptions o;
  o.keep_dims = keep;
  fake::AddOp(g, code, {in, Int32Vector(g, axes)}, y, o);
  g.outputs = {y};
  Floats want(Count(kept), init);
  for (size_t i = 0; i < x.size(); ++i) {
    Ints c = Coords(i, d);
    for (size_t k = 0; k < d.size(); ++k) {
      if (reduced[k]) c[k] = 0;
    }
    float& w = want[Flat(c, kept)];
    w = f(w, x[i]);
  }
  Expect(name, b, g, {Wire(type, x)}, want, kPortAbs, kPortRel);
}

void CaseArgReduce(const Backend& b, const char* name, LiteRtOpCode code,
                   LiteRtElementType type, const Ints& d, int axis,
                   LiteRtElementType out_type, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t a =
      static_cast<size_t>(axis < 0 ? axis + static_cast<int>(d.size()) : axis);
  const Floats x = type == kI32 ? RandomInts(Count(d), seed, 1000, -500)
                                : Random(Count(d), seed);
  Ints od = d;
  od.erase(od.begin() + a);
  LiteRtTensor in = TypedInput(g, type, d),
               y = fake::AddTypedTensor(g, out_type, od);
  fake::AddOp(g, code, {in, Int32Vector(g, {axis})}, y);
  g.outputs = {y};
  Floats want(Count(od), 0.f), best(Count(od), 0.f);
  for (size_t i = 0; i < x.size(); ++i) {
    Ints c = Coords(i, d);
    const int k = c[a];
    c.erase(c.begin() + a);
    const size_t o = Flat(c, od);
    const bool better =
        code == kLiteRtOpCodeTflArgMax ? x[i] > best[o] : x[i] < best[o];
    if (k == 0 || better)
      best[o] = x[i], want[o] = static_cast<float>(k);  // ties keep the first
  }
  Expect(name, b, g, {Wire(type, x)}, want);
}

void CaseCumsum(const Backend& b, const char* name, LiteRtElementType type,
                const Ints& d, int axis, bool exclusive, bool reverse,
                uint32_t seed) {
  LiteRtSubgraphT g;
  const Floats x = type == kI32 ? RandomInts(Count(d), seed, 20, -10)
                                : Random(Count(d), seed);
  LiteRtTensor in = TypedInput(g, type, d),
               y = fake::AddTypedTensor(g, type, d);
  fake::OpOptions o;
  o.exclusive = exclusive, o.reverse = reverse;
  fake::AddOp(g, kLiteRtOpCodeTflCumsum, {in, Int32Vector(g, {axis})}, y, o);
  g.outputs = {y};
  const size_t a =
      static_cast<size_t>(axis < 0 ? axis + static_cast<int>(d.size()) : axis);
  Floats want(x.size(), 0.f);
  for (size_t i = 0; i < x.size(); ++i) {
    const Ints c = Coords(i, d);
    for (int k = 0; k < d[a]; ++k) {
      const bool take = reverse ? (exclusive ? k > c[a] : k >= c[a])
                                : (exclusive ? k < c[a] : k <= c[a]);
      if (!take) continue;
      Ints s = c;
      s[a] = k;
      want[i] += x[Flat(s, d)];
    }
  }
  Expect(name, b, g, {Wire(type, x)}, want, kPortAbs, kPortRel);
}

void CaseTopK(const Backend& b, const char* name, LiteRtElementType type,
              const Ints& d, int k, LiteRtElementType index_type) {
  LiteRtSubgraphT g;
  const size_t n = Count(d), cols = static_cast<size_t>(d.back());
  Floats x(n);  // distinct values: 37 is prime to the sizes used
  for (size_t i = 0; i < n; ++i)
    x[i] = static_cast<float>((i * 37) % n) - static_cast<float>(n / 2);
  Ints od = d;
  od.back() = k;
  LiteRtTensor in = TypedInput(g, type, d);
  LiteRtTensor values = fake::AddTypedTensor(g, type, od),
               indices = fake::AddTypedTensor(g, index_type, od);
  fake::AddMultiOutputOp(g, kLiteRtOpCodeTflTopkV2, {in, Int32Vector(g, {k})},
                         {values, indices});
  g.outputs = {values, indices};
  Floats want_v, want_i;
  for (size_t r = 0; r < n / cols; ++r) {
    std::vector<size_t> order(cols);
    for (size_t j = 0; j < cols; ++j) order[j] = j;
    std::stable_sort(order.begin(), order.end(), [&](size_t p, size_t q) {
      return x[r * cols + p] > x[r * cols + q];
    });
    for (int j = 0; j < k; ++j) {
      want_v.push_back(x[r * cols + order[j]]);
      want_i.push_back(static_cast<float>(order[j]));
    }
  }
  ExpectAll(name, b, g, {Wire(type, x)}, {want_v, want_i});
}

// `start`, `step` and `count` per input axis are the expected selection (count
// 1 for a shrunk axis).
void CaseStridedSlice(const Backend& b, const char* name,
                      LiteRtElementType type, const Ints& d,
                      const std::vector<int32_t>& begin,
                      const std::vector<int32_t>& end,
                      const std::vector<int32_t>& strides,
                      const fake::OpOptions& o, const Ints& od,
                      const Ints& start, const Ints& step, const Ints& count,
                      uint32_t seed) {
  LiteRtSubgraphT g;
  const Floats x =
      type == kI32 ? RandomInts(Count(d), seed, 100) : Random(Count(d), seed);
  LiteRtTensor in = TypedInput(g, type, d),
               y = fake::AddTypedTensor(g, type, od);
  fake::AddOp(
      g, kLiteRtOpCodeTflStridedSlice,
      {in, Int32Vector(g, begin), Int32Vector(g, end), Int32Vector(g, strides)},
      y, o);
  g.outputs = {y};
  Floats want(Count(count));
  for (size_t i = 0; i < want.size(); ++i) {
    Ints c = Coords(i, count);
    for (size_t k = 0; k < c.size(); ++k) c[k] = start[k] + c[k] * step[k];
    want[i] = x[Flat(c, d)];
  }
  Expect(name, b, g, {Wire(type, x)}, want);
}

Floats Part(const Floats& x, const Ints& d, size_t axis, int start, int len) {
  Ints od = d;
  od[axis] = len;
  Floats y(Count(od));
  for (size_t i = 0; i < y.size(); ++i) {
    Ints c = Coords(i, od);
    c[axis] += start;
    y[i] = x[Flat(c, d)];
  }
  return y;
}

// SPLIT (`sizes` all equal) or SPLIT_V (`sizes` as given, one may be -1 and is
// then `fill`).
void CaseSplit(const Backend& b, const char* name, bool v,
               LiteRtElementType type, const Ints& d, int axis,
               const std::vector<int32_t>& sizes, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t a =
      static_cast<size_t>(axis < 0 ? axis + static_cast<int>(d.size()) : axis);
  const Floats x =
      type == kI32 ? RandomInts(Count(d), seed, 100) : Random(Count(d), seed);
  int known = 0;
  for (int32_t s : sizes) known += s > 0 ? s : 0;
  LiteRtTensor in = TypedInput(g, type, d);
  std::vector<LiteRtTensor> outs;
  std::vector<Floats> want;
  int start = 0;
  for (int32_t s : sizes) {
    const int len = s > 0 ? s : d[a] - known;
    Ints od = d;
    od[a] = len;
    outs.push_back(fake::AddTypedTensor(g, type, od));
    want.push_back(Part(x, d, a, start, len));
    start += len;
  }
  if (v) {
    fake::AddMultiOutputOp(g, kLiteRtOpCodeTflSplitV,
                           {in, Int32Vector(g, sizes), Int32Vector(g, {axis})},
                           outs);
  } else {
    fake::AddMultiOutputOp(g, kLiteRtOpCodeTflSplit,
                           {Int32Vector(g, {axis}), in}, outs);
  }
  g.outputs = outs;
  ExpectAll(name, b, g, {Wire(type, x)}, want);
}

void CaseUnpack(const Backend& b, const char* name, LiteRtElementType type,
                const Ints& d, int axis, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t a =
      static_cast<size_t>(axis < 0 ? axis + static_cast<int>(d.size()) : axis);
  const Floats x =
      type == kI32 ? RandomInts(Count(d), seed, 100) : Random(Count(d), seed);
  Ints od = d;
  od.erase(od.begin() + a);
  LiteRtTensor in = TypedInput(g, type, d);
  std::vector<LiteRtTensor> outs;
  std::vector<Floats> want;
  for (int k = 0; k < d[a]; ++k) {
    outs.push_back(fake::AddTypedTensor(g, type, od));
    want.push_back(Part(x, d, a, k, 1));
  }
  fake::OpOptions o;
  o.axis = axis;
  fake::AddMultiOutputOp(g, kLiteRtOpCodeTflUnpack, {in}, outs, o);
  g.outputs = outs;
  ExpectAll(name, b, g, {Wire(type, x)}, want);
}

// Maps an output coordinate to the input coordinate it copies; false where the
// output is `fill`.
using IndexMap = std::function<bool(Ints*)>;

Floats Remap(const Floats& x, const Ints& d, const Ints& od,
             const IndexMap& map, float fill) {
  Floats y(Count(od));
  for (size_t i = 0; i < y.size(); ++i) {
    Ints c = Coords(i, od);
    y[i] = map(&c) ? x[Flat(c, d)] : fill;
  }
  return y;
}

// A one-input op with constant int32 operands; the reference maps output
// coordinates to input ones.
void CaseIndexOp(
    const Backend& b, const char* name, LiteRtOpCode code,
    LiteRtElementType type, const Ints& d,
    const std::vector<std::pair<Ints, std::vector<int32_t>>>& operands,
    const Ints& od, const IndexMap& map, uint32_t seed,
    const fake::OpOptions& o = {}, const Floats& extra_value = {},
    float fill = 0.f) {
  LiteRtSubgraphT g;
  const Floats x = type == kI32 ? RandomInts(Count(d), seed, 100, -50)
                                : Random(Count(d), seed);
  std::vector<LiteRtTensor> ins = {TypedInput(g, type, d)};
  for (const auto& [dims, values] : operands)
    ins.push_back(fake::AddInt32Constant(g, dims, values));
  if (!extra_value.empty()) ins.push_back(TypedConst(g, type, {}, extra_value));
  LiteRtTensor y = fake::AddTypedTensor(g, type, od);
  fake::AddOp(g, code, ins, y, o);
  g.outputs = {y};
  Expect(name, b, g, {Wire(type, x)}, Remap(x, d, od, map, fill));
}

void CaseTile(const Backend& b, const char* name, LiteRtElementType type,
              const Ints& d, const std::vector<int32_t>& multiples,
              uint32_t seed) {
  Ints od = d;
  for (size_t i = 0; i < d.size(); ++i) od[i] *= multiples[i];
  CaseIndexOp(
      b, name, kLiteRtOpCodeTflTile, type, d,
      {{{static_cast<int>(d.size())}, multiples}}, od,
      [&](Ints* c) {
        for (size_t i = 0; i < c->size(); ++i) (*c)[i] %= d[i];
        return true;
      },
      seed);
}

void CaseReverse(const Backend& b, const char* name, LiteRtElementType type,
                 const Ints& d, const std::vector<int32_t>& axes,
                 uint32_t seed) {
  CaseIndexOp(
      b, name, kLiteRtOpCodeTflReverseV2, type, d,
      {{{static_cast<int>(axes.size())}, axes}}, d,
      [&](Ints* c) {
        for (int32_t a : axes) {
          const size_t k =
              static_cast<size_t>(a < 0 ? a + static_cast<int>(d.size()) : a);
          (*c)[k] = d[k] - 1 - (*c)[k];
        }
        return true;
      },
      seed);
}

void CasePadV2(const Backend& b, const char* name, LiteRtElementType type,
               const Ints& d, const std::vector<int32_t>& pads, float value,
               uint32_t seed) {
  Ints od = d;
  for (size_t i = 0; i < d.size(); ++i) od[i] += pads[2 * i] + pads[2 * i + 1];
  CaseIndexOp(
      b, name, kLiteRtOpCodeTflPadv2, type, d,
      {{{static_cast<int>(d.size()), 2}, pads}}, od,
      [&](Ints* c) {
        for (size_t i = 0; i < c->size(); ++i) {
          (*c)[i] -= pads[2 * i];
          if ((*c)[i] < 0 || (*c)[i] >= d[i]) return false;
        }
        return true;
      },
      seed, {}, {value}, value);
}

void CaseMirrorPad(const Backend& b, const char* name, LiteRtElementType type,
                   const Ints& d, const std::vector<int32_t>& pads,
                   bool symmetric, uint32_t seed) {
  Ints od = d;
  for (size_t i = 0; i < d.size(); ++i) od[i] += pads[2 * i] + pads[2 * i + 1];
  fake::OpOptions o;
  o.mirror_mode = symmetric ? 1 : 0;
  CaseIndexOp(
      b, name, kLiteRtOpCodeTflMirrorPad, type, d,
      {{{static_cast<int>(d.size()), 2}, pads}}, od,
      [&](Ints* c) {
        for (size_t i = 0; i < c->size(); ++i) {
          int& k = (*c)[i];
          k -= pads[2 * i];
          if (k < 0) k = symmetric ? -k - 1 : -k;
          if (k >= d[i]) k = symmetric ? 2 * d[i] - 1 - k : 2 * d[i] - 2 - k;
        }
        return true;
      },
      seed, o);
}

void CaseSpaceDepth(const Backend& b, const char* name, bool to_depth,
                    const Ints& d, int block, uint32_t seed) {
  const Ints od =
      to_depth ? Ints{d[0], d[1] / block, d[2] / block, d[3] * block * block}
               : Ints{d[0], d[1] * block, d[2] * block, d[3] / (block * block)};
  fake::OpOptions o;
  o.block_size = block;
  CaseIndexOp(
      b, name,
      to_depth ? kLiteRtOpCodeTflSpaceToDepth : kLiteRtOpCodeTflDepthToSpace,
      kF32, d, {}, od,
      [&](Ints* c) {
        Ints& v = *c;
        if (to_depth) {
          const int offset = v[3] / d[3];
          v = {v[0], v[1] * block + offset / block,
               v[2] * block + offset % block, v[3] % d[3]};
        } else {
          const int offset = (v[1] % block) * block + v[2] % block;
          v = {v[0], v[1] / block, v[2] / block, offset * od[3] + v[3]};
        }
        return true;
      },
      seed, o);
}

// SPACE_TO_BATCH_ND and BATCH_TO_SPACE_ND on NHWC with a 2-D block, as TFLite's
// reference kernels.
void CaseSpaceBatch(const Backend& b, const char* name, bool to_batch,
                    const Ints& d, const std::vector<int32_t>& block,
                    const std::vector<int32_t>& pads, const Ints& od,
                    uint32_t seed) {
  const int bh = block[0], bw = block[1];
  CaseIndexOp(
      b, name,
      to_batch ? kLiteRtOpCodeTflSpaceToBatchNd
               : kLiteRtOpCodeTflBatchToSpaceNd,
      kF32, d, {{{2}, block}, {{2, 2}, pads}}, od,
      [&](Ints* c) {
        Ints& v = *c;
        if (to_batch) {
          const int n = v[0] % d[0], shift = v[0] / d[0];
          const int h = v[1] * bh + shift / bw - pads[0],
                    w = v[2] * bw + shift % bw - pads[2];
          if (h < 0 || h >= d[1] || w < 0 || w >= d[2]) return false;
          v = {n, h, w, v[3]};
        } else {  // the input batch whose block offset lands on this output
                  // position
          const int h = v[1] + pads[0], w = v[2] + pads[2];
          v = {((h % bh) * bw + w % bw) * od[0] + v[0], h / bh, w / bw, v[3]};
        }
        return true;
      },
      seed);
}

void CaseGather(const Backend& b, const char* name, LiteRtElementType type,
                const Ints& pd, LiteRtElementType idx_type, const Ints& id,
                const Floats& indices, bool indices_const, int axis,
                uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t a =
      static_cast<size_t>(axis < 0 ? axis + static_cast<int>(pd.size()) : axis);
  const Floats x =
      type == kI32 ? RandomInts(Count(pd), seed, 100) : Random(Count(pd), seed);
  Ints od(pd.begin(), pd.begin() + a);
  od.insert(od.end(), id.begin(), id.end());
  od.insert(od.end(), pd.begin() + a + 1, pd.end());
  LiteRtTensor p = TypedInput(g, type, pd);
  LiteRtTensor idx = indices_const ? TypedConst(g, idx_type, id, indices)
                                   : TypedInput(g, idx_type, id);
  LiteRtTensor y = fake::AddTypedTensor(g, type, od);
  fake::OpOptions o;
  o.axis = axis;
  fake::AddOp(g, kLiteRtOpCodeTflGather, {p, idx}, y, o);
  g.outputs = {y};
  Floats want(Count(od));
  for (size_t i = 0; i < want.size(); ++i) {
    const Ints c = Coords(i, od);
    Ints src(c.begin(), c.begin() + a);
    const Ints ic(c.begin() + a, c.begin() + a + id.size());
    src.push_back(static_cast<int>(indices[Flat(ic, id)]));
    src.insert(src.end(), c.begin() + a + id.size(), c.end());
    want[i] = x[Flat(src, pd)];
  }
  std::vector<Floats> in = {Wire(type, x)};
  if (!indices_const) in.push_back(Wire(idx_type, indices));
  Expect(name, b, g, in, want);
}

void CaseOneHot(const Backend& b, const char* name, const Floats& indices,
                int depth, int axis, float on, float off) {
  LiteRtSubgraphT g;
  const int n = static_cast<int>(indices.size());
  const Ints od = axis == -1 ? Ints{n, depth} : Ints{depth, n};
  LiteRtTensor idx = TypedInput(g, kI32, {n}), y = fake::AddTensor(g, od);
  fake::OpOptions o;
  o.axis = axis;
  fake::AddOp(g, kLiteRtOpCodeTflOneHot,
              {idx, TypedConst(g, kI32, {}, {static_cast<float>(depth)}),
               TypedConst(g, kF32, {}, {on}), TypedConst(g, kF32, {}, {off})},
              y, o);
  g.outputs = {y};
  Floats want(Count(od));
  for (size_t i = 0; i < want.size(); ++i) {
    const Ints c = Coords(i, od);
    const int row = axis == -1 ? c[0] : c[1], pos = axis == -1 ? c[1] : c[0];
    want[i] = static_cast<int>(indices[row]) == pos ? on : off;
  }
  Expect(name, b, g, {Wire(kI32, indices)}, want, kPortAbs, kPortRel);
}

// Index tuples outside the output are dropped.
void CaseScatterNd(const Backend& b, const char* name,
                   LiteRtElementType idx_type, const Ints& id,
                   const Floats& indices, bool indices_const, const Ints& od,
                   uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t k = static_cast<size_t>(id.back());
  Ints ud(id.begin(), id.end() - 1);
  ud.insert(ud.end(), od.begin() + k, od.end());
  const Floats u = Random(Count(ud), seed);
  LiteRtTensor idx = indices_const ? TypedConst(g, idx_type, id, indices)
                                   : TypedInput(g, idx_type, id);
  LiteRtTensor upd = Input(g, ud), y = fake::AddTensor(g, od);
  std::vector<int32_t> shape(od.begin(), od.end());
  fake::AddOp(g, kLiteRtOpCodeTflScatterNd, {idx, upd, Int32Vector(g, shape)},
              y);
  g.outputs = {y};
  Floats want(Count(od), 0.f);
  const size_t tuples = Count(id) / k,
               slice = Count(od) / Count(Ints(od.begin(), od.begin() + k));
  for (size_t t = 0; t < tuples; ++t) {
    size_t base = 0;
    bool inside = true;
    for (size_t j = 0; j < k; ++j) {
      const int v = static_cast<int>(indices[t * k + j]);
      inside = inside && v >= 0 && v < od[j];
      base = base * static_cast<size_t>(od[j]) +
             static_cast<size_t>(std::max(v, 0));
    }
    if (!inside) continue;
    for (size_t s = 0; s < slice; ++s)
      want[base * slice + s] += u[t * slice + s];
  }
  std::vector<Floats> in;
  if (!indices_const) in.push_back(Wire(idx_type, indices));
  in.push_back(u);
  Expect(name, b, g, in, want, kPortAbs, kPortRel);
}

// Rows whose id is outside [0, segments) are dropped; empty segments hold the
// identity.
void CaseSegment(const Backend& b, const char* name, LiteRtOpCode code,
                 int cols, const std::vector<int32_t>& ids, int segments,
                 uint32_t seed) {
  LiteRtSubgraphT g;
  const int rows = static_cast<int>(ids.size());
  const Floats x = Random(static_cast<size_t>(rows) * cols, seed, 0.5f, 1.5f);
  LiteRtTensor in = Input(g, {rows, cols}),
               y = fake::AddTensor(g, {segments, cols});
  std::vector<LiteRtTensor> ins = {in, fake::AddInt32Constant(g, {rows}, ids)};
  if (code != kLiteRtOpCodeTflSegmentSum)
    ins.push_back(TypedConst(g, kI32, {}, {static_cast<float>(segments)}));
  fake::AddOp(g, code, ins, y);
  g.outputs = {y};
  float identity = 0.f;
  if (code == kLiteRtOpCodeTflUnsortedSegmentMax)
    identity = std::numeric_limits<float>::lowest();
  if (code == kLiteRtOpCodeTflUnsortedSegmentMin)
    identity = std::numeric_limits<float>::max();
  if (code == kLiteRtOpCodeTflUnsortedSegmentProd) identity = 1.f;
  Floats want(static_cast<size_t>(segments) * cols, identity);
  for (int r = 0; r < rows; ++r) {
    if (ids[r] < 0 || ids[r] >= segments) continue;
    for (int j = 0; j < cols; ++j) {
      float& acc = want[static_cast<size_t>(ids[r]) * cols + j];
      const float v = x[static_cast<size_t>(r) * cols + j];
      switch (code) {
        case kLiteRtOpCodeTflUnsortedSegmentMax:
          acc = std::max(acc, v);
          break;
        case kLiteRtOpCodeTflUnsortedSegmentMin:
          acc = std::min(acc, v);
          break;
        case kLiteRtOpCodeTflUnsortedSegmentProd:
          acc *= v;
          break;
        default:
          acc += v;
          break;
      }
    }
  }
  Expect(name, b, g, {x}, want, kPortAbs, kPortRel);
}

// TFLite's TRANSPOSE_CONV: every input pixel scatters filter * x into the
// output, offset by the padding of the forward convolution whose input has the
// output's size.
void CaseTransposeConv(const Backend& b, const char* name, const Ints& xd,
                       const Ints& wd, const Ints& od, bool same, int stride,
                       bool bias, uint32_t act, uint32_t seed) {
  LiteRtSubgraphT g;
  const Floats x = Random(Count(xd), seed), w = Random(Count(wd), seed + 1),
               bv = Random(static_cast<size_t>(wd[0]), seed + 2);
  LiteRtTensor in = Input(g, xd), y = fake::AddTensor(g, od);
  std::vector<LiteRtTensor> ins = {Int32Vector(g, {od[0], od[1], od[2], od[3]}),
                                   fake::AddConstant(g, wd, w), in};
  if (bias) ins.push_back(fake::AddConstant(g, {wd[0]}, bv));
  fake::OpOptions o;
  o.padding = same ? 0 : 1;
  o.stride_h = o.stride_w = stride;
  o.fused_activation = act;
  fake::AddOp(g, kLiteRtOpCodeTflTransposeConv, ins, y, o);
  g.outputs = {y};
  const int oc = wd[0], kh = wd[1], kw = wd[2], ic = wd[3];
  int pad[2];
  for (int i = 0; i < 2; ++i) {
    const int o_size = od[1 + i], k = wd[1 + i];
    const int conv_out =
        same ? (o_size + stride - 1) / stride : (o_size - k + stride) / stride;
    pad[i] = std::max((conv_out - 1) * stride + k - o_size, 0) / 2;
  }
  Floats want(Count(od), 0.f);
  for (int n = 0; n < xd[0]; ++n)
    for (int iy = 0; iy < xd[1]; ++iy)
      for (int ix = 0; ix < xd[2]; ++ix)
        for (int ky = 0; ky < kh; ++ky)
          for (int kx = 0; kx < kw; ++kx) {
            const int oy = iy * stride - pad[0] + ky,
                      ox = ix * stride - pad[1] + kx;
            if (oy < 0 || oy >= od[1] || ox < 0 || ox >= od[2]) continue;
            for (int co = 0; co < oc; ++co)
              for (int ci = 0; ci < ic; ++ci) {
                want[Flat({n, oy, ox, co}, od)] +=
                    x[Flat({n, iy, ix, ci}, xd)] *
                    w[Flat({co, ky, kx, ci}, wd)];
              }
          }
  for (size_t i = 0; i < want.size(); ++i)
    want[i] = Activate(want[i] + (bias ? bv[i % oc] : 0.f), act);
  Expect(name, b, g, {x}, want, kPortAbs, kPortRel);
}

void CaseL2Pool(const Backend& b, const char* name, const Ints& xd, int k,
                const Window& win, uint32_t seed) {
  LiteRtSubgraphT g;
  const Floats x = Random(Count(xd), seed);
  const int oh = OutSize(win.same, xd[1], k, win.sh, 1),
            ow = OutSize(win.same, xd[2], k, win.sw, 1);
  LiteRtTensor in = Input(g, xd),
               y = fake::AddTensor(g, {xd[0], oh, ow, xd[3]});
  fake::OpOptions o = Opts(win, 0);
  o.filter_h = o.filter_w = k;
  fake::AddOp(g, kLiteRtOpCodeTflL2Pool2d, {in}, y, o);
  g.outputs = {y};
  Floats squares = x;
  for (float& v : squares) v *= v;
  Floats want = RefPool(squares, xd, k, k, win, true, 0);
  for (float& v : want) v = std::sqrt(v);
  Expect(name, b, g, {x}, want, kPortAbs, kPortRel);
}

// TFLite's reference RESIZE_BILINEAR and RESIZE_NEAREST_NEIGHBOR.
void CaseResize(const Backend& b, const char* name, bool nearest,
                const Ints& xd, int oh, int ow, bool align, bool half,
                uint32_t seed) {
  LiteRtSubgraphT g;
  const Floats x = Random(Count(xd), seed);
  const Ints od = {xd[0], oh, ow, xd[3]};
  LiteRtTensor in = Input(g, xd), y = fake::AddTensor(g, od);
  fake::OpOptions o;
  o.align_corners = align, o.half_pixel_centers = half;
  fake::AddOp(g,
              nearest ? kLiteRtOpCodeTflResizeNearestNeighbor
                      : kLiteRtOpCodeTflResizeBilinear,
              {in, Int32Vector(g, {oh, ow})}, y, o);
  g.outputs = {y};
  auto scale = [&](int in_size, int out_size) {
    return align && out_size > 1
               ? static_cast<float>(in_size - 1) /
                     static_cast<float>(out_size - 1)
               : static_cast<float>(in_size) / static_cast<float>(out_size);
  };
  const float sh = scale(xd[1], oh), sw = scale(xd[2], ow);
  auto at = [&](int n, int h, int w, int c) {
    return x[Flat({n, h, w, c}, xd)];
  };
  Floats want(Count(od));
  for (size_t i = 0; i < want.size(); ++i) {
    const Ints c = Coords(i, od);
    if (nearest) {
      auto source = [&](int v, float s, int size) {
        const float f = (static_cast<float>(v) + (half ? 0.5f : 0.f)) * s;
        int r = std::min(
            static_cast<int>(align ? std::round(f) : std::floor(f)), size - 1);
        return half ? std::max(r, 0) : r;
      };
      want[i] =
          at(c[0], source(c[1], sh, xd[1]), source(c[2], sw, xd[2]), c[3]);
    } else {
      auto source = [&](int v, float s, int size, float* f, int* lo, int* hi) {
        *f = half ? (static_cast<float>(v) + 0.5f) * s - 0.5f
                  : static_cast<float>(v) * s;
        *lo = std::max(static_cast<int>(std::floor(*f)), 0);
        *hi = std::min(static_cast<int>(std::ceil(*f)), size - 1);
      };
      float fy, fx;
      int y0, y1, x0, x1;
      source(c[1], sh, xd[1], &fy, &y0, &y1);
      source(c[2], sw, xd[2], &fx, &x0, &x1);
      const float dy = fy - static_cast<float>(y0),
                  dx = fx - static_cast<float>(x0);
      want[i] = at(c[0], y0, x0, c[3]) * (1 - dy) * (1 - dx) +
                at(c[0], y1, x0, c[3]) * dy * (1 - dx) +
                at(c[0], y0, x1, c[3]) * (1 - dy) * dx +
                at(c[0], y1, x1, c[3]) * dy * dx;
    }
  }
  Expect(name, b, g, {x}, want, kPortAbs, kPortRel);
}

void CasePorted(const Backend& b) {
  // Element-wise.
  const Ints d = {2, 3, 4};
  const size_t n = Count(d);
  CaseMap(b, "square f32", kLiteRtOpCodeTflSquare, kF32, d,
          Random(n, 600, -3.f, 3.f), [](float v) { return v * v; });
  CaseMap(b, "square i32", kLiteRtOpCodeTflSquare, kI32, {2, 4},
          RandomInts(8, 601, 200, -100), [](float v) { return v * v; });
  CaseZip(
      b, "squared difference broadcast", kLiteRtOpCodeTflSquaredDifference,
      kF32, d, {4}, true, Random(n, 602), Random(4, 603),
      [](float x, float y) { return (x - y) * (x - y); }, kF32);
  CaseZip(
      b, "pow", kLiteRtOpCodeTflPow, kF32, {2, 4}, {2, 4}, false,
      Random(8, 604, 0.5f, 2.f), Random(8, 605, -2.f, 2.f),
      [](float x, float y) { return std::pow(x, y); }, kF32);
  CaseZip(
      b, "pow constant exponent", kLiteRtOpCodeTflPow, kF32, d, {}, true,
      Random(n, 606, -2.f, 2.f), {2.f},
      [](float x, float y) { return std::pow(x, y); }, kF32);
  CaseMap(b, "floor", kLiteRtOpCodeTflFloor, kF32, d, Random(n, 607, -9.f, 9.f),
          [](float v) { return std::floor(v); });
  CaseMap(b, "ceil", kLiteRtOpCodeTflCeil, kF32, d, Random(n, 608, -9.f, 9.f),
          [](float v) { return std::ceil(v); });
  CaseMap(b, "round half to even", kLiteRtOpCodeTflRound, kF32, {2, 4},
          {-2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 0.4f, -0.6f},
          [](float v) { return std::nearbyint(v); });
  CaseMap(b, "round", kLiteRtOpCodeTflRound, kF32, d, Random(n, 609, -9.f, 9.f),
          [](float v) { return std::nearbyint(v); });
  CaseMap(b, "sign", kLiteRtOpCodeTflSign, kF32, {6},
          {-3.f, 0.f, 2.5f, -0.1f, 0.f, 7.f},
          [](float v) { return static_cast<float>((v > 0.f) - (v < 0.f)); });
  CaseZip(
      b, "floor div f32", kLiteRtOpCodeTflFloorDiv, kF32, {2, 8}, {2, 8}, false,
      Random(16, 610, -9.f, 9.f), Random(16, 611, 0.5f, 3.f),
      [](float x, float y) { return std::floor(x / y); }, kF32);
  CaseZip(
      b, "floor div f32 constant divisor", kLiteRtOpCodeTflFloorDiv, kF32,
      {2, 8}, {}, true, Random(16, 612, -9.f, 9.f), {-2.f},
      [](float x, float y) { return std::floor(x / y); }, kF32);
  CaseZip(b, "floor mod f32", kLiteRtOpCodeTflFloorMod, kF32, {2, 8}, {2, 8},
          false, Random(16, 613, -9.f, 9.f),
          {1.5f, -1.5f, 2.f, -2.f, 3.f, -3.f, 0.7f, -0.7f, 1.5f, -1.5f, 2.f,
           -2.f, 3.f, -3.f, 0.7f, -0.7f},
          FloorModRef, kF32);
  const Floats signed_a = RandomInts(16, 614, 41, -20);
  const Floats signed_b = {3, -3, 2, -2, 0,  5, -5, 1,
                           7, -7, 0, 4,  -4, 6, -6, 1};
  CaseZip(
      b, "floor div i32 signs and zero divisor", kLiteRtOpCodeTflFloorDiv, kI32,
      {16}, {16}, false, signed_a, signed_b,
      [](float x, float y) { return IntFloorRef(true, x, y); }, kI32, 0.f, 0.f);
  CaseZip(
      b, "floor mod i32 signs and zero divisor", kLiteRtOpCodeTflFloorMod, kI32,
      {16}, {16}, false, signed_a, signed_b,
      [](float x, float y) { return IntFloorRef(false, x, y); }, kI32, 0.f,
      0.f);
  {
    Floats big_a = RandomInts(64 * 64, 615, 1 << 25, -(1 << 24)),
           big_b(64 * 64);
    const Floats small = RandomInts(64 * 64, 616, 2001, -1000),
                 large = RandomInts(64 * 64, 617, 1 << 25, -(1 << 24));
    for (size_t i = 0; i < big_b.size(); ++i)
      big_b[i] = i % 3 == 0 ? large[i] : small[i];
    CaseZip(
        b, "floor mod i32 large", kLiteRtOpCodeTflFloorMod, kI32, {64, 64},
        {64, 64}, false, big_a, big_b,
        [](float x, float y) { return IntFloorRef(false, x, y); }, kI32, 0.f,
        0.f);
  }
  CaseAddN(b, "add n 3", kF32, {2, 3}, 3, 618);
  CaseAddN(b, "add n 4 rank 1", kF32, {5}, 4, 619);
  CaseAddN(b, "add n i32", kI32, {2, 3}, 2, 620);
  CaseMap(b, "logical not", kLiteRtOpCodeTflLogicalNot, kBool, {2, 4},
          RandomInts(8, 621, 2), [](float v) { return v == 0.f ? 1.f : 0.f; });
  CaseZip(
      b, "logical or broadcast", kLiteRtOpCodeTflLogicalOr, kBool, {3, 4}, {4},
      true, RandomInts(12, 622, 2), RandomInts(4, 623, 2),
      [](float x, float y) { return (x != 0.f || y != 0.f) ? 1.f : 0.f; },
      kBool);
  CaseZip(
      b, "logical or", kLiteRtOpCodeTflLogicalOr, kBool, {6}, {6}, false,
      RandomInts(6, 624, 2), RandomInts(6, 625, 2),
      [](float x, float y) { return (x != 0.f || y != 0.f) ? 1.f : 0.f; },
      kBool);
  {
    fake::OpOptions approx;
    approx.approximate = true;
    CaseMap(b, "gelu", kLiteRtOpCodeTflGelu, kF32, d, Random(n, 626, -4.f, 4.f),
            [](float v) {
              return 0.5f * v * (1.f + std::erf(v / std::sqrt(2.f)));
            });
    CaseMap(
        b, "gelu approximate", kLiteRtOpCodeTflGelu, kF32, d,
        Random(n, 627, -4.f, 4.f),
        [](float v) {
          return 0.5f * v *
                 (1.f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
        },
        approx);
  }
  CaseMap(b, "hard swish", kLiteRtOpCodeTflHardSwish, kF32, d,
          Random(n, 628, -5.f, 5.f), [](float v) {
            return v * std::min(std::max(v + 3.f, 0.f), 6.f) / 6.f;
          });
  CaseMap(b, "elu", kLiteRtOpCodeTflElu, kF32, d, Random(n, 629, -3.f, 3.f),
          [](float v) { return v < 0.f ? std::expm1(v) : v; });
  {
    fake::OpOptions o;
    o.alpha = 0.2f;
    CaseMap(
        b, "leaky relu", kLiteRtOpCodeTflLeakyRelu, kF32, d,
        Random(n, 630, -3.f, 3.f),
        [](float v) { return v < 0.f ? 0.2f * v : v; }, o);
  }
  CasePrelu(b, "prelu constant channel alpha", d, {4}, true, 631);
  CasePrelu(b, "prelu input alpha", {2, 5}, {2, 5}, false, 632);
  CaseMap(b, "relu 0 to 1", kLiteRtOpCodeTflRelu0To1, kF32, d,
          Random(n, 633, -2.f, 2.f),
          [](float v) { return std::min(std::max(v, 0.f), 1.f); });
  CaseLogSoftmax(b, "log softmax", 3, 6, 634);
  CaseL2Norm(b, "l2 normalization rank 1", {8}, 1.f, 635);
  CaseL2Norm(b, "l2 normalization rank 2", {3, 5}, 1.f, 636);
  CaseL2Norm(b, "l2 normalization rank 4", {2, 3, 4, 5}, 1.f, 637);
  CaseL2Norm(b, "l2 normalization wide rows", {4, 1024}, 1.f, 638);
  CaseL2Norm(b, "l2 normalization single column", {6, 1}, 1.f, 639);
  CaseL2Norm(b, "l2 normalization floor", {3, 5}, 1e-9f, 640);

  // Constant results.
  CaseZerosLike(b, "zeros like f32", kF32, false, 650);
  CaseZerosLike(b, "zeros like i32", kI32, false, 651);
  CaseZerosLike(b, "zeros like then add", kF32, true, 652);
  CaseFill(b, "fill constant", kF32, 2.5f, false, kLiteRtOpCodeTflCustom, 653);
  CaseFill(b, "fill constant then add", kF32, 2.5f, false, kLiteRtOpCodeTflAdd,
           654);
  CaseFill(b, "fill zero then add", kF32, 0.f, false, kLiteRtOpCodeTflAdd, 655);
  CaseFill(b, "fill one then mul", kF32, 1.f, false, kLiteRtOpCodeTflMul, 656);
  CaseFill(b, "fill zero i32 cast then add", kI32, 0.f, false,
           kLiteRtOpCodeTflAdd, 657);
  CaseFill(b, "fill runtime value", kF32, -1.25f, true, kLiteRtOpCodeTflCustom,
           658);
  CaseShape(b, "shape rank 3", kI32, false, 659);
  CaseShape(b, "shape i64", kI64, false, 660);
  CaseShape(b, "shape then cast add", kI32, true, 661);
  CaseRange(b, "range f32 plus input", kF32, 0.5f, 4.5f, 0.5f,
            {0.5f, 1.f, 1.5f, 2.f, 2.5f, 3.f, 3.5f, 4.f}, true, 662);
  CaseRange(b, "range i32", kI32, 0, 8, 1, {0, 1, 2, 3, 4, 5, 6, 7}, true, 663);
  CaseRange(b, "range i32 step 2", kI32, 0, 5, 2, {0, 2, 4}, true, 664);
  CaseRange(b, "range i32 negative", kI32, 5, -1, -2, {5, 3, 1}, true, 665);
  CaseRange(b, "range alone", kI32, 2, 6, 1, {2, 3, 4, 5}, false, 666);

  // Reductions, arg reductions, scans.
  auto max_f = [](float a, float c) { return std::max(a, c); };
  auto min_f = [](float a, float c) { return std::min(a, c); };
  const float lowest = std::numeric_limits<float>::lowest(),
              highest = std::numeric_limits<float>::max();
  CaseReduce(b, "reduce max", kLiteRtOpCodeTflReduceMax, kF32, d, {1}, false,
             Random(n, 670), lowest, max_f);
  CaseReduce(b, "reduce max keep dims", kLiteRtOpCodeTflReduceMax, kF32, d,
             {0, 2}, true, Random(n, 671), lowest, max_f);
  CaseReduce(b, "reduce max i32", kLiteRtOpCodeTflReduceMax, kI32, d, {-1},
             false, RandomInts(n, 672, 100, -50), lowest, max_f);
  CaseReduce(b, "reduce min", kLiteRtOpCodeTflReduceMin, kF32, d, {2}, false,
             Random(n, 673), highest, min_f);
  CaseReduce(b, "reduce min keep dims i32", kLiteRtOpCodeTflReduceMin, kI32, d,
             {1}, true, RandomInts(n, 674, 100, -50), highest, min_f);
  auto mul_f = [](float a, float c) { return a * c; };
  CaseReduce(b, "reduce prod mid", kLiteRtOpCodeTflReduceProd, kF32, d, {1},
             false, Random(n, 675, 0.5f, 1.5f), 1.f, mul_f);
  CaseReduce(b, "reduce prod last keep", kLiteRtOpCodeTflReduceProd, kF32, d,
             {2}, true, Random(n, 676, 0.5f, 1.5f), 1.f, mul_f);
  CaseReduce(b, "reduce prod all keep", kLiteRtOpCodeTflReduceProd, kF32, d,
             {0, 1, 2}, true, Random(n, 677, 0.8f, 1.2f), 1.f, mul_f);
  auto any_f = [](float a, float c) {
    return (a != 0.f || c != 0.f) ? 1.f : 0.f;
  };
  CaseReduce(b, "reduce any", kLiteRtOpCodeTflReduceAny, kBool, d, {1}, false,
             RandomInts(n, 678, 4, -2), 0.f, any_f);
  CaseReduce(b, "reduce any keep dims", kLiteRtOpCodeTflReduceAny, kBool, d,
             {0, 2}, true, RandomInts(n, 679, 2), 0.f, any_f);
  CaseArgReduce(b, "arg max last axis", kLiteRtOpCodeTflArgMax, kF32, {3, 7},
                -1, kI32, 680);
  CaseArgReduce(b, "arg max axis 0 i64", kLiteRtOpCodeTflArgMax, kF32, {5, 4},
                0, kI64, 681);
  CaseArgReduce(b, "arg max i32 input", kLiteRtOpCodeTflArgMax, kI32, d, 1,
                kI32, 682);
  CaseArgReduce(b, "arg min", kLiteRtOpCodeTflArgMin, kF32, d, 2, kI32, 683);
  CaseArgReduce(b, "arg min i64", kLiteRtOpCodeTflArgMin, kF32, {6}, 0, kI64,
                684);
  CaseCumsum(b, "cumsum", kF32, d, 1, false, false, 685);
  CaseCumsum(b, "cumsum exclusive", kF32, d, -1, true, false, 686);
  CaseCumsum(b, "cumsum reverse", kF32, d, 0, false, true, 687);
  CaseCumsum(b, "cumsum exclusive reverse i32", kI32, {3, 5}, 1, true, true,
             688);
  CaseTopK(b, "topk", kF32, {3, 8}, 3, kI32);
  CaseTopK(b, "topk i64 indices", kF32, {2, 2, 6}, 2, kI64);
  CaseTopK(b, "topk all", kI32, {5}, 5, kI32);

  // Data movement.
  fake::OpOptions shrink;
  shrink.shrink_axis_mask = 5;
  CaseStridedSlice(b, "strided slice shrink", kF32, {3, 4, 5}, {1, 0, 2},
                   {2, 4, 3}, {1, 1, 1}, shrink, {4}, {1, 0, 2}, {1, 1, 1},
                   {1, 4, 1}, 690);
  fake::OpOptions end_masked;
  end_masked.end_mask = 2;
  CaseStridedSlice(b, "strided slice reverse masked", kF32, {4, 6}, {0, 5},
                   {4, 0}, {1, -1}, end_masked, {4, 6}, {0, 5}, {1, -1}, {4, 6},
                   691);
  CaseStridedSlice(b, "strided slice negative index", kF32, {4, 6}, {-3, 1},
                   {-1, -1}, {1, 2}, {}, {2, 2}, {1, 1}, {1, 2}, {2, 2}, 692);
  fake::OpOptions begin_masked;
  begin_masked.begin_mask = 1;
  CaseStridedSlice(b, "strided slice step 3 i32", kI32, {10}, {7}, {10}, {3},
                   begin_masked, {4}, {0}, {3}, {4}, 693);
  fake::OpOptions shrink_all;
  shrink_all.shrink_axis_mask = 3;
  CaseStridedSlice(b, "strided slice to scalar", kF32, {2, 3}, {1, -1}, {2, 3},
                   {1, 1}, shrink_all, {}, {1, 2}, {1, 1}, {1, 1}, 694);
  CaseSplit(b, "split axis 1", false, kF32, {4, 6}, 1, {2, 2, 2}, 700);
  CaseSplit(b, "split negative axis i32", false, kI32, {4, 3}, -2, {2, 2}, 701);
  CaseSplit(b, "split v", true, kF32, {2, 6}, 1, {1, -1, 2}, 702);
  CaseSplit(b, "split v axis 0", true, kF32, {5, 2}, 0, {3, 2}, 703);
  CaseUnpack(b, "unpack axis 1", kF32, {3, 2, 4}, 1, 704);
  CaseUnpack(b, "unpack to scalars i32", kI32, {3}, 0, 705);
  CaseTile(b, "tile", kF32, {2, 3}, {2, 1}, 706);
  CaseTile(b, "tile three axes i32", kI32, {2, 1, 3}, {1, 4, 2}, 707);
  CaseReverse(b, "reverse axis 1", kF32, d, {1}, 708);
  CaseReverse(b, "reverse two axes i32", kI32, d, {0, -1}, 709);
  CasePadV2(b, "pad v2", kF32, {2, 3}, {1, 0, 2, 1}, -1.5f, 710);
  CasePadV2(b, "pad v2 i32", kI32, {1, 3, 2}, {0, 0, 1, 1, 0, 2}, 7.f, 711);
  CaseMirrorPad(b, "mirror pad reflect", kF32, {3, 4}, {1, 2, 2, 1}, false,
                712);
  CaseMirrorPad(b, "mirror pad symmetric", kF32, {3, 4}, {3, 0, 1, 4}, true,
                713);
  CaseMirrorPad(b, "mirror pad nhwc i32", kI32, {1, 3, 3, 2},
                {0, 0, 1, 1, 2, 2, 0, 0}, false, 714);
  CaseGather(b, "gather rows", kF32, {5, 4}, kI32, {3}, {4, 0, 2}, false, 0,
             720);
  CaseGather(b, "gather axis 1 rank 2 indices", kF32, {3, 5, 2}, kI32, {2, 2},
             {0, 4, 1, 1}, true, 1, 721);
  CaseGather(b, "gather scalar index", kF32, {4, 3}, kI32, {}, {2}, false, 0,
             722);
  CaseGather(b, "gather i64 indices i32 params", kI32, {6}, kI64, {4},
             {5, 0, 3, 3}, false, -1, 723);
  CaseOneHot(b, "one hot last", {0, 2, 1, 0}, 3, -1, 1.f, 0.f);
  CaseOneHot(b, "one hot axis 0", {1, 0, 2, 1}, 3, 0, 5.f, -1.f);
  CaseOneHot(b, "one hot out of range", {0, 1, -1, 3}, 1, -1, 1.f, 0.f);
  CaseScatterNd(b, "scatter nd", kI32, {4, 1}, {4, 0, 6, 2}, true, {8}, 730);
  CaseScatterNd(b, "scatter nd slices runtime indices", kI32, {3, 2},
                {0, 1, 3, 4, 2, 0}, false, {4, 5, 2}, 731);
  CaseScatterNd(b, "scatter nd i64 out of range dropped", kI64, {4, 1},
                {1, 9, -1, 3}, false, {5, 3}, 732);
  CaseScatterNd(b, "scatter nd duplicates add", kI32, {256, 1},
                Floats(256, 0.f), true, {4}, 733);
  CaseSegment(b, "segment sum", kLiteRtOpCodeTflSegmentSum, 2, {0, 0, 1, 1}, 2,
              740);
  const LiteRtOpCode segment_codes[] = {
      kLiteRtOpCodeTflUnsortedSegmentSum, kLiteRtOpCodeTflUnsortedSegmentMax,
      kLiteRtOpCodeTflUnsortedSegmentMin, kLiteRtOpCodeTflUnsortedSegmentProd};
  const char* segment_names[] = {"unsorted segment sum", "unsorted segment max",
                                 "unsorted segment min",
                                 "unsorted segment prod"};
  for (size_t i = 0; i < 4; ++i) {
    CaseSegment(b, segment_names[i], segment_codes[i], 2, {0, 0, -1, 2, 2, 2},
                4, 741 + static_cast<uint32_t>(i));
  }
  CaseSegment(b, "unsorted segment sum duplicates",
              kLiteRtOpCodeTflUnsortedSegmentSum, 2,
              std::vector<int32_t>(1024, 0), 1, 745);
  CaseSegment(b, "unsorted segment max duplicates",
              kLiteRtOpCodeTflUnsortedSegmentMax, 2,
              std::vector<int32_t>(1024, 0), 1, 746);

  // Spatial.
  CaseTransposeConv(b, "transpose conv same stride 2", {1, 4, 4, 3},
                    {2, 3, 3, 3}, {1, 8, 8, 2}, true, 2, false, 0, 750);
  CaseTransposeConv(b, "transpose conv valid stride 2", {1, 4, 4, 3},
                    {2, 3, 3, 3}, {1, 9, 9, 2}, false, 2, false, 0, 751);
  CaseTransposeConv(b, "transpose conv same bias relu", {2, 5, 5, 2},
                    {3, 3, 3, 2}, {2, 5, 5, 3}, true, 1, true, 1, 752);
  CaseTransposeConv(b, "transpose conv 2x2 stride 2", {1, 3, 3, 4},
                    {4, 2, 2, 4}, {1, 6, 6, 4}, true, 2, true, 0, 753);
  CaseL2Pool(b, "l2 pool valid", {1, 4, 4, 2}, 2, {false, 2, 2, 1, 1}, 760);
  CaseL2Pool(b, "l2 pool same", {1, 5, 5, 2}, 3, {true, 2, 2, 1, 1}, 761);
  CaseResize(b, "resize bilinear", false, {1, 3, 3, 2}, 5, 5, false, false,
             762);
  CaseResize(b, "resize bilinear align corners", false, {1, 3, 3, 2}, 5, 5,
             true, false, 763);
  CaseResize(b, "resize bilinear align corners odd", false, {1, 2, 4, 1}, 4, 7,
             true, false, 764);
  CaseResize(b, "resize bilinear half pixel", false, {1, 3, 3, 2}, 5, 5, false,
             true, 765);
  CaseResize(b, "resize bilinear down", false, {2, 6, 5, 3}, 3, 2, false, false,
             766);
  CaseResize(b, "resize nearest", true, {1, 3, 3, 2}, 5, 5, false, false, 767);
  CaseResize(b, "resize nearest align corners", true, {1, 3, 3, 2}, 5, 5, true,
             false, 768);
  CaseResize(b, "resize nearest half pixel", true, {1, 3, 3, 2}, 5, 5, false,
             true, 769);
  CaseResize(b, "resize nearest down", true, {1, 6, 4, 2}, 3, 2, false, false,
             770);
  CaseSpaceDepth(b, "space to depth", true, {1, 4, 6, 2}, 2, 771);
  CaseSpaceDepth(b, "depth to space", false, {1, 2, 3, 8}, 2, 772);
  CaseSpaceBatch(b, "space to batch no pad", true, {1, 4, 4, 2}, {2, 2},
                 {0, 0, 0, 0}, {4, 2, 2, 2}, 773);
  CaseSpaceBatch(b, "space to batch pad", true, {1, 3, 3, 1}, {2, 2},
                 {1, 0, 1, 0}, {4, 2, 2, 1}, 774);
  CaseSpaceBatch(b, "batch to space no crop", false, {4, 2, 2, 2}, {2, 2},
                 {0, 0, 0, 0}, {1, 4, 4, 2}, 775);
  CaseSpaceBatch(b, "batch to space crop", false, {4, 2, 2, 1}, {2, 2},
                 {1, 0, 1, 0}, {1, 3, 3, 1}, 776);
}

// Ported ops that must stay on the CPU; only the partitioner runs, so these
// also run on the mock.
void CasePortedRejections(const Backend& b) {
  auto selected = [&](LiteRtSubgraphT& g) {
    LiteRtOpListT list;
    REQUIRE_OK(b.plugin_api->compiler_plugin_partition(b.plugin, b.soc.c_str(),
                                                       &g, &list));
    return list.ops.size();
  };
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = TypedInput(g, kI32, {4}), c = TypedInput(g, kI32, {4}),
                 y = fake::AddTypedTensor(g, kI32, {4});
    fake::AddOp(g, kLiteRtOpCodeTflPow, {x, c}, y);
    CHECK(selected(g) == 0);  // integer pow
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 3}), v = Input(g, {}),
                 y = fake::AddTensor(g, {3, 3});
    fake::AddOp(g, kLiteRtOpCodeTflPadv2,
                {x, fake::AddInt32Constant(g, {2, 2}, {1, 0, 0, 0}), v}, y);
    CHECK(selected(g) == 0);  // the padding value must be a constant
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {3, 4}), y = fake::AddTensor(g, {6, 4});
    fake::AddOp(g, kLiteRtOpCodeTflMirrorPad,
                {x, fake::AddInt32Constant(g, {2, 2}, {3, 0, 0, 0})}, y);
    CHECK(selected(g) == 0);  // REFLECT padding must be smaller than the dim
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {1, 3, 3, 2}),
                 y = fake::AddTensor(g, {1, 5, 5, 2});
    fake::OpOptions o;
    o.align_corners = o.half_pixel_centers = true;
    fake::AddOp(g, kLiteRtOpCodeTflResizeBilinear, {x, Int32Vector(g, {5, 5})},
                y, o);
    CHECK(selected(g) ==
          0);  // TFLite rejects align_corners with half_pixel_centers
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {4, 6}), y = fake::AddTensor(g, {4, 6});
    fake::OpOptions o;
    o.ellipsis_mask = 1;
    fake::AddOp(g, kLiteRtOpCodeTflStridedSlice,
                {x, Int32Vector(g, {0, 0}), Int32Vector(g, {4, 6}),
                 Int32Vector(g, {1, 1})},
                y, o);
    CHECK(selected(g) == 0);  // ellipsis masks are not lowered
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor p = Input(g, {2, 5}), idx = TypedInput(g, kI32, {2, 3}),
                 y = fake::AddTensor(g, {2, 3});
    fake::OpOptions o;
    o.axis = 1, o.batch_dims = 1;
    fake::AddOp(g, kLiteRtOpCodeTflGather, {p, idx}, y, o);
    CHECK(selected(g) == 0);  // batched gather
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {3, 8}), k = TypedInput(g, kI32, {});
    LiteRtTensor v = fake::AddTensor(g, {3, 2}),
                 i = fake::AddTypedTensor(g, kI32, {3, 2});
    fake::AddMultiOutputOp(g, kLiteRtOpCodeTflTopkV2, {x, k}, {v, i});
    CHECK(selected(g) == 0);  // k must be a constant
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor s = TypedInput(g, kI32, {}),
                 y = fake::AddTypedTensor(g, kI32, {4});
    fake::AddOp(g, kLiteRtOpCodeTflRange,
                {s, TypedConst(g, kI32, {}, {4}), TypedConst(g, kI32, {}, {1})},
                y);
    CHECK(selected(g) == 0);  // a runtime start gives a dynamic shape
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = TypedInput(g, kI32, {4, 2}),
                 y = fake::AddTypedTensor(g, kI32, {2, 2});
    fake::AddOp(g, kLiteRtOpCodeTflUnsortedSegmentSum,
                {x, fake::AddInt32Constant(g, {4}, {0, 1, 0, 1}),
                 TypedConst(g, kI32, {}, {2})},
                y);
    CHECK(selected(g) == 0);  // segment reductions are float only
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 3}), a = TypedInput(g, kI32, {1}),
                 y = fake::AddTensor(g, {2, 3});
    fake::AddOp(g, kLiteRtOpCodeTflCumsum, {x, a}, y);
    CHECK(selected(g) == 0);  // the axis must be a constant
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {4, 6});
    LiteRtTensor y0 = fake::AddTensor(g, {4, 2}),
                 y1 = fake::AddTensor(g, {4, 3});
    fake::AddMultiOutputOp(g, kLiteRtOpCodeTflSplit, {Int32Vector(g, {1}), x},
                           {y0, y1});
    CHECK(selected(g) == 0);  // SPLIT's parts must be equal
  }
}

void CaseTypedRejections(const Backend& b) {
  auto selected = [&](LiteRtSubgraphT& g) {
    LiteRtOpListT list;
    REQUIRE_OK(b.plugin_api->compiler_plugin_partition(b.plugin, b.soc.c_str(),
                                                       &g, &list));
    return list.ops.size();
  };
  const LiteRtElementType kI32 = kLiteRtElementTypeInt32,
                          kI64 = kLiteRtElementTypeInt64,
                          kBool = kLiteRtElementTypeBool;
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = TypedInput(g, kI32, {4}),
                 c = TypedConst(g, kI32, {}, {1.f});
    LiteRtTensor y = fake::AddTypedTensor(g, kI32, {4});
    fake::AddOp(g, kLiteRtOpCodeTflAdd, {x, c}, y, 1u);
    CHECK(selected(g) == 0);  // an int32 add with a fused activation
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = TypedInput(g, kI32, {4}), c = TypedInput(g, kI32, {4});
    LiteRtTensor y = fake::AddTypedTensor(g, kI32, {4});
    fake::AddOp(g, kLiteRtOpCodeTflDiv, {x, c}, y);
    CHECK(selected(g) == 0);  // integer division truncates in TFLite
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = TypedInput(g, kI32, {4}),
                 y = fake::AddTypedTensor(g, kI32, {4});
    fake::AddOp(g, kLiteRtOpCodeTflCast, {x}, y);
    CHECK(selected(g) == 0);  // a cast to the same type
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor c = TypedInput(g, kBool, {3}), x = Input(g, {2, 3}),
                 y = Input(g, {2, 3});
    LiteRtTensor out = fake::AddTensor(g, {2, 3});
    fake::AddOp(g, kLiteRtOpCodeTflSelect, {c, x, y}, out);
    CHECK(selected(g) == 0);  // SELECT with a vector condition picks rows; only
                              // SELECT_V2 broadcasts
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor p = Input(g, {4, 3}), idx = Input(g, {2, 1}),
                 y = fake::AddTensor(g, {2, 3});
    fake::AddOp(g, kLiteRtOpCodeTflGatherNd, {p, idx}, y);  // float indices
    CHECK(selected(g) == 0);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor p = Input(g, {4, 3}), idx = TypedInput(g, kI64, {2, 1}),
                 y = fake::AddTensor(g, {2, 4});
    fake::AddOp(g, kLiteRtOpCodeTflGatherNd, {p, idx}, y);
    CHECK(selected(g) == 0);  // the output shape does not match
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor a = TypedInput(g, kI32, {}), c = TypedInput(g, kI64, {});
    LiteRtTensor y = fake::AddTypedTensor(g, kI32, {2});
    fake::OpOptions o;
    fake::AddOp(g, kLiteRtOpCodeTflPack, {a, c}, y, o);
    CHECK(selected(g) == 0);  // mixed element types
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor a = TypedInput(g, kBool, {4}),
                 ax = fake::AddInt32Constant(g, {1}, {0});
    LiteRtTensor y = fake::AddTypedTensor(g, kBool, {});
    fake::AddOp(g, kLiteRtOpCodeTflReduceAll, {a, ax}, y);
    CHECK(selected(g) == 0);  // reducing everything away gives a rank-0 result,
                              // which is not lowered
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor a = TypedInput(g, kI32, {4}), c = TypedInput(g, kI64, {4});
    LiteRtTensor y = fake::AddTypedTensor(g, kBool, {4});
    fake::AddOp(g, kLiteRtOpCodeTflLess, {a, c}, y);
    CHECK(selected(g) == 0);  // operands of different types
  }
}

// ---- Element types and quantization ----
//
// These also run on the mock, which evaluates every integer type, fp16, bf16
// and fp64 (through fp32) and implements convert, quantizelinear,
// dequantizelinear, unpack_int4 and gather.

// TFLite's affine quantization: halves round away from zero, then saturate.
float QuantRef(double v, float scale, int64_t zp, LiteRtElementType type) {
  double lo = -128, hi = 127;
  if (type == kLiteRtElementTypeUInt8) lo = 0, hi = 255;
  if (type == kLiteRtElementTypeInt16) lo = -32768, hi = 32767;
  return static_cast<float>(std::min(
      hi, std::max(lo, std::round(v / scale) + static_cast<double>(zp))));
}

// Two int4 values per byte, the first in the low nibble.
Bytes PackInt4(const Floats& v) {
  Bytes out((v.size() + 1) / 2, 0);
  for (size_t i = 0; i < v.size(); ++i) {
    out[i / 2] |=
        static_cast<uint8_t>((static_cast<int>(v[i]) & 0xf) << (4 * (i % 2)));
  }
  return out;
}

// A quantized constant holding the stored values `q`; one scale is per-tensor,
// several per-channel along `axis`.
LiteRtTensor QuantConst(LiteRtSubgraphT& g, LiteRtElementType type,
                        const Ints& dims, const Floats& q,
                        const std::vector<float>& scales,
                        const std::vector<int64_t>& zps, int axis = 0) {
  LiteRtTensor t = nullptr;
  if (type == kLiteRtElementTypeInt4 || type == kLiteRtElementTypeUInt4) {
    const Bytes packed = PackInt4(q);
    t = fake::AddTypedConstant(g, type, dims, packed.data(), packed.size());
  } else {
    t = TypedConst(g, type, dims, q);
  }
  fake::Quantize(t, scales, zps, axis);
  return t;
}

LiteRtTensor QuantTensor(LiteRtSubgraphT& g, LiteRtElementType type,
                         const Ints& dims, float scale, int64_t zp,
                         bool input) {
  LiteRtTensor t =
      input ? TypedInput(g, type, dims) : fake::AddTypedTensor(g, type, dims);
  fake::Quantize(t, {scale}, {zp});
  return t;
}

// The real values of stored `q`: per-tensor, per-channel along `axis`, or in
// blocks of `block` along the last axis (scales laid out row-major as [..., K /
// block]).
Floats DequantRef(const Floats& q, const Ints& dims,
                  const std::vector<float>& scales,
                  const std::vector<int64_t>& zps, int axis, int block = 0) {
  Floats r(q.size());
  const std::vector<size_t> st = RowStrides(dims);
  for (size_t i = 0; i < q.size(); ++i) {
    size_t c = 0;
    if (block > 0) {
      c = i / static_cast<size_t>(block);
    } else if (scales.size() > 1) {
      c = (i / st[static_cast<size_t>(axis)]) %
          static_cast<size_t>(dims[static_cast<size_t>(axis)]);
    }
    r[i] = (q[i] - static_cast<float>(zps[c])) * scales[c];
  }
  return r;
}

void CaseByteSizes() {
  LiteRtRankedTensorType t{};
  t.layout.rank = 2;
  t.layout.dimensions[0] = 3;
  t.layout.dimensions[1] = 5;
  size_t n = 0;
  t.element_type = kLiteRtElementTypeInt4;
  CHECK(amd::PackedByteSize(t, &n) &&
        n == 8);  // 15 values, two per byte, rounded up
  t.element_type = kLiteRtElementTypeUInt4;
  CHECK(amd::PackedByteSize(t, &n) && n == 8);
  t.layout.dimensions[1] = 4;
  CHECK(amd::PackedByteSize(t, &n) && n == 6);
  t.element_type = kLiteRtElementTypeBFloat16;
  CHECK(amd::PackedByteSize(t, &n) && n == 24);
  const std::pair<LiteRtElementType, size_t> sizes[] = {
      {kLiteRtElementTypeInt8, 1},         {kLiteRtElementTypeUInt8, 1},
      {kLiteRtElementTypeInt16, 2},        {kLiteRtElementTypeUInt16, 2},
      {kLiteRtElementTypeUInt32, 4},       {kLiteRtElementTypeUInt64, 8},
      {kLiteRtElementTypeBFloat16, 2},     {kLiteRtElementTypeFloat64, 8},
      {kLiteRtElementTypeFloat8E4M3FN, 1}, {kLiteRtElementTypeFloat8E5M2, 1},
      {kLiteRtElementTypeInt4, 0},         {kLiteRtElementTypeComplex64, 0}};
  for (const auto& s : sizes) CHECK(amd::ElementByteSize(s.first) == s.second);
  CHECK(amd::IsSubByteType(kLiteRtElementTypeInt4) &&
        amd::IsSubByteType(kLiteRtElementTypeUInt4) &&
        !amd::IsSubByteType(kLiteRtElementTypeInt8));
  CHECK(PackInt4({1, -2, 7, -8, 0}) == Bytes({0xE1, 0x87, 0x00}));
}

void CaseDtypes(const Backend& b) {
  const LiteRtElementType kF32 = kLiteRtElementTypeFloat32,
                          kI8 = kLiteRtElementTypeInt8,
                          kU8 = kLiteRtElementTypeUInt8,
                          kI16 = kLiteRtElementTypeInt16,
                          kU16 = kLiteRtElementTypeUInt16,
                          kI32 = kLiteRtElementTypeInt32,
                          kU32 = kLiteRtElementTypeUInt32,
                          kI64 = kLiteRtElementTypeInt64,
                          kU64 = kLiteRtElementTypeUInt64,
                          kF64 = kLiteRtElementTypeFloat64,
                          kBf16 = kLiteRtElementTypeBFloat16;
  // CAST truncates toward zero into integers.
  CaseCast(b, "cast f32 to int8", kF32, kI8,
           {-3.75f, 0.f, 2.5f, 7.25f, -100.f, 100.f}, {-3, 0, 2, 7, -100, 100});
  CaseCast(b, "cast f32 to uint8", kF32, kU8, {0.f, 2.5f, 7.25f, 200.9f},
           {0, 2, 7, 200});
  CaseCast(b, "cast f32 to int16", kF32, kI16, {-300.5f, 12.25f, 32000.f},
           {-300, 12, 32000});
  CaseCast(b, "cast f32 to uint16", kF32, kU16, {0.f, 12.9f, 65000.f},
           {0, 12, 65000});
  CaseCast(b, "cast f32 to uint32", kF32, kU32, {0.f, 7.5f, 100000.f},
           {0, 7, 100000});
  CaseCast(b, "cast f32 to uint64", kF32, kU64, {0.f, 7.5f, 1000000.f},
           {0, 7, 1000000});
  CaseCast(b, "cast f32 to f64", kF32, kF64, {1.5f, -2.25f, 1e-3f},
           {1.5f, -2.25f, 1e-3f});
  CaseCast(b, "cast f32 to bf16", kF32, kBf16, {1.5f, -2.25f, 3.0078125f, 0.1f},
           {1.5f, -2.25f, RoundBf16(3.0078125f), RoundBf16(0.1f)});
  CaseCast(b, "cast int8 to f32", kI8, kF32, {-128, -1, 0, 127},
           {-128, -1, 0, 127});
  CaseCast(b, "cast uint8 to int32", kU8, kI32, {0, 255, 17}, {0, 255, 17});
  CaseCast(b, "cast int16 to f32", kI16, kF32, {-32768, 5, 32767},
           {-32768, 5, 32767});
  CaseCast(b, "cast uint16 to int32", kU16, kI32, {0, 65535, 9}, {0, 65535, 9});
  CaseCast(b, "cast uint32 to f32", kU32, kF32, {0, 4000000, 3},
           {0, 4000000, 3});
  CaseCast(b, "cast uint64 to int64", kU64, kI64, {0, 123456, 3},
           {0, 123456, 3});
  CaseCast(b, "cast f64 to f32", kF64, kF32, {1.25f, -3.5f}, {1.25f, -3.5f});
  CaseCast(b, "cast bf16 to f32", kBf16, kF32, {1.5f, -0.375f},
           {1.5f, -0.375f});
  CaseCast(b, "cast int8 to int16", kI8, kI16, {-5, 7}, {-5, 7});
  CaseCast(b, "cast bf16 to f64", kBf16, kF64, {2.5f, -6.f}, {2.5f, -6.f});

  // Element-wise ops run natively on every integer type, bf16 and fp64.
  const Floats small = RandomInts(12, 300, 20, -10),
               small2 = RandomInts(4, 301, 20, -10);
  const Floats pos = RandomInts(12, 302, 90, 1),
               pos2 = RandomInts(4, 303, 90, 1);
  auto add = [](float x, float y) { return x + y; };
  CaseZip(b, "add int8", kLiteRtOpCodeTflAdd, kI8, {3, 4}, {4}, false, small,
          small2, add, kI8);
  CaseZip(b, "add uint8 constant", kLiteRtOpCodeTflAdd, kU8, {3, 4}, {4}, true,
          pos, pos2, add, kU8);
  CaseZip(
      b, "mul int16", kLiteRtOpCodeTflMul, kI16, {3, 4}, {4}, false, small,
      small2, [](float x, float y) { return x * y; }, kI16);
  CaseZip(
      b, "max uint16", kLiteRtOpCodeTflMaximum, kU16, {3, 4}, {4}, false, pos,
      pos2, [](float x, float y) { return std::fmax(x, y); }, kU16);
  CaseZip(b, "add uint32", kLiteRtOpCodeTflAdd, kU32, {3, 4}, {4}, false, pos,
          pos2, add, kU32);
  CaseZip(
      b, "sub int64", kLiteRtOpCodeTflSub, kI64, {3, 4}, {4}, false, small,
      small2, [](float x, float y) { return x - y; }, kI64);
  Floats quarters = small, quarters2 = small2;
  for (float& v : quarters) v *= 0.25f;
  for (float& v : quarters2) v *= 0.25f;
  CaseZip(b, "add bf16", kLiteRtOpCodeTflAdd, kBf16, {3, 4}, {4}, false,
          quarters, quarters2, add, kBf16);
  CaseZip(
      b, "sub f64", kLiteRtOpCodeTflSub, kF64, {3, 4}, {4}, false, quarters,
      quarters2, [](float x, float y) { return x - y; }, kF64);
  for (LiteRtElementType t : {kI8, kU8, kI16, kU16, kU32, kU64, kBf16, kF64}) {
    CaseTypedReshape(b, "reshape typed", t, {2, 6}, {3, 4},
                     310 + static_cast<uint32_t>(t));
  }

  // bf16 and fp64 FULLY_CONNECTED run in fp32.
  for (LiteRtElementType t : {kBf16, kF64}) {
    LiteRtSubgraphT g;
    const int m = 3, k = 8, n = 4;
    Floats x = Random(static_cast<size_t>(m) * k, 320),
           w = Random(static_cast<size_t>(n) * k, 321), bias = Random(n, 322);
    for (Floats* v : {&x, &w, &bias}) {
      for (float& e : *v) e = std::round(e * 8.f) / 8.f;  // exact in bf16
    }
    LiteRtTensor xt = TypedInput(g, t, {m, k}),
                 y = fake::AddTypedTensor(g, t, {m, n});
    fake::AddOp(g, kLiteRtOpCodeTflFullyConnected,
                {xt, TypedConst(g, t, {n, k}, w), TypedConst(g, t, {n}, bias)},
                y);
    g.outputs = {y};
    Floats want = RefFullyConnected(x, m, k, w, n, bias, 0);
    if (t == kBf16) {
      for (float& e : want) e = RoundBf16(e);
    }
    Expect(t == kBf16 ? "fully connected bf16" : "fully connected f64", b, g,
           {Wire(t, x)}, want, 1e-2f, 1e-2f);
  }
}

void CaseQuantOps(const Backend& b) {
  const LiteRtElementType kI8 = kLiteRtElementTypeInt8,
                          kU8 = kLiteRtElementTypeUInt8,
                          kI16 = kLiteRtElementTypeInt16;
  const Ints d = {2, 6};
  struct Q {
    LiteRtElementType type;
    float scale;
    int64_t zp;
    const char* name;
  };
  // QUANTIZE: fp32 to integers, with saturation.
  for (const Q& c : {Q{kI8, 0.05f, -3, "quantize int8"},
                     Q{kU8, 0.1f, 128, "quantize uint8 saturating"},
                     Q{kI16, 0.001f, 0, "quantize int16"}}) {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, d),
                 y = QuantTensor(g, c.type, d, c.scale, c.zp, false);
    fake::AddOp(g, kLiteRtOpCodeTflQuantize, {x}, y);
    g.outputs = {y};
    const Floats xv =
        Random(Count(d), 400 + static_cast<uint32_t>(c.type), -20.f, 20.f);
    Floats want(xv.size());
    for (size_t i = 0; i < xv.size(); ++i)
      want[i] = QuantRef(xv[i], c.scale, c.zp, c.type);
    Expect(c.name, b, g, {xv}, want, 0.f, 0.f);
  }
  // DEQUANTIZE of a runtime input.
  for (const Q& c : {Q{kI8, 0.05f, -3, "dequantize int8"},
                     Q{kU8, 0.1f, 128, "dequantize uint8"}}) {
    LiteRtSubgraphT g;
    LiteRtTensor x = QuantTensor(g, c.type, d, c.scale, c.zp, true),
                 y = fake::AddTensor(g, d);
    fake::AddOp(g, kLiteRtOpCodeTflDequantize, {x}, y);
    g.outputs = {y};
    const Floats q = c.type == kI8 ? RandomInts(Count(d), 410, 256, -128)
                                   : RandomInts(Count(d), 411, 256);
    Expect(c.name, b, g, {Wire(c.type, q)},
           DequantRef(q, d, {c.scale}, {c.zp}, 0));
  }
  {  // requantize
    LiteRtSubgraphT g;
    LiteRtTensor x = QuantTensor(g, kI8, d, 0.05f, -3, true),
                 y = QuantTensor(g, kI8, d, 0.08f, 5, false);
    fake::AddOp(g, kLiteRtOpCodeTflQuantize, {x}, y);
    g.outputs = {y};
    const Floats q = RandomInts(Count(d), 420, 256, -128);
    const Floats r = DequantRef(q, d, {0.05f}, {-3}, 0);
    Floats want(q.size());
    for (size_t i = 0; i < q.size(); ++i)
      want[i] = QuantRef(r[i], 0.08f, 5, kI8);
    Expect("requantize int8", b, g, {Wire(kI8, q)}, want, 1.01f,
           0.f);  // ties may round either way
  }
  // DEQUANTIZE of constants (per-channel int8, int4 and uint4, fp16) feeding an
  // ADD.
  auto dequant_add =
      [&](const char* name, LiteRtElementType type, const Ints& wd,
          const Floats& q, const std::vector<float>& scales,
          const std::vector<int64_t>& zps, int axis, const Floats& real) {
        LiteRtSubgraphT g;
        LiteRtTensor c = type == kLiteRtElementTypeFloat16
                             ? TypedConst(g, type, wd, q)
                             : QuantConst(g, type, wd, q, scales, zps, axis);
        LiteRtTensor w = fake::AddTensor(g, wd), x = Input(g, wd),
                     y = fake::AddTensor(g, wd);
        fake::AddOp(g, kLiteRtOpCodeTflDequantize, {c}, w);
        fake::AddOp(g, kLiteRtOpCodeTflAdd, {x, w}, y);
        g.outputs = {y};
        const Floats xv = Random(Count(wd), 430);
        Floats want(xv.size());
        for (size_t i = 0; i < xv.size(); ++i) want[i] = xv[i] + real[i];
        Expect(name, b, g, {xv}, want);
      };
  const Ints wd = {4, 6};
  const Floats q8 = RandomInts(Count(wd), 440, 256, -128),
               q4 = RandomInts(Count(wd), 441, 16, -8),
               u4 = RandomInts(Count(wd), 442, 16);
  const std::vector<float> s6 = {0.1f, 0.2f, 0.05f, 0.3f, 0.01f, 0.07f},
                           s4 = {0.1f, 0.2f, 0.05f, 0.3f};
  const std::vector<int64_t> z6 = {0, 1, -2, 3, 0, 5}, z4 = {0, 0, 0, 0};
  dequant_add("dequantize int8 per-channel axis 1", kI8, wd, q8, s6, z6, 1,
              DequantRef(q8, wd, s6, z6, 1));
  dequant_add("dequantize int4 per-channel", kLiteRtElementTypeInt4, wd, q4, s4,
              z4, 0, DequantRef(q4, wd, s4, z4, 0));
  dequant_add("dequantize uint4 per-tensor", kLiteRtElementTypeUInt4, wd, u4,
              {0.25f}, {8}, 0, DequantRef(u4, wd, {0.25f}, {8}, 0));
  const Floats h = Random(Count(wd), 443);
  dequant_add("dequantize fp16 constant", kLiteRtElementTypeFloat16, wd, h, {},
              {}, 0, RoundHalf(h));
}

std::vector<float> PerRow(int n, float base) {
  std::vector<float> s(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i)
    s[static_cast<size_t>(i)] = base * static_cast<float>(1 + i % 5);
  return s;
}

// FULLY_CONNECTED with quantized weights; block > 0 is block-wise along K with
// fp32 scales (and, for uint4, int32 zero points of 8).
void CaseHybridFc(const Backend& b, const char* name, LiteRtElementType type,
                  int m, int k, int n, const std::vector<float>& scales,
                  const std::vector<int64_t>& zps, int block, uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints wd = {n, k};
  const Floats q =
      type == kLiteRtElementTypeUInt8   ? RandomInts(Count(wd), seed, 256)
      : type == kLiteRtElementTypeInt8  ? RandomInts(Count(wd), seed, 256, -128)
      : type == kLiteRtElementTypeUInt4 ? RandomInts(Count(wd), seed, 16)
                                        : RandomInts(Count(wd), seed, 16, -8);
  LiteRtTensor w = nullptr;
  std::vector<float> s = scales;
  std::vector<int64_t> z = zps;
  if (block > 0) {
    const Bytes packed = PackInt4(q);
    w = fake::AddTypedConstant(g, type, wd, packed.data(), packed.size());
    const int groups = k / block;
    s = Random(static_cast<size_t>(n * groups), seed + 3, 0.01f, 0.1f);
    const bool unsigned4 = type == kLiteRtElementTypeUInt4;
    z.assign(s.size(), unsigned4 ? 8 : 0);
    fake::QuantizeBlockWise(
        w, fake::AddConstant(g, {n, groups}, s),
        unsigned4 ? fake::AddInt32Constant(g, {n, groups},
                                           std::vector<int32_t>(s.size(), 8))
                  : nullptr,
        block);
  } else {
    w = QuantConst(g, type, wd, q, scales, zps, 0);
  }
  const Floats bias = Random(n, seed + 1),
               x = Random(static_cast<size_t>(m) * k, seed + 2);
  LiteRtTensor xt = Input(g, {m, k}), y = fake::AddTensor(g, {m, n});
  fake::AddOp(g, kLiteRtOpCodeTflFullyConnected,
              {xt, w, fake::AddConstant(g, {n}, bias)}, y);
  g.outputs = {y};
  Expect(
      name, b, g, {x},
      RefFullyConnected(x, m, k, DequantRef(q, wd, s, z, 0, block), n, bias, 0),
      1e-4f, 1e-4f);
}

// EMBEDDING_LOOKUP of a quantized table: the rows are gathered, then only those
// are dequantized.
void CaseHybridLookup(const Backend& b, const char* name,
                      LiteRtElementType type, int rows, int cols,
                      const std::vector<float>& scales,
                      const std::vector<int64_t>& zps, int block,
                      uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints td = {rows, cols};
  const Floats q = type == kLiteRtElementTypeInt4
                       ? RandomInts(Count(td), seed, 16, -8)
                       : RandomInts(Count(td), seed, 256, -128);
  const Floats ids = {3, 0, 5, 3};
  std::vector<float> s = scales;
  std::vector<int64_t> z = zps;
  LiteRtTensor table = nullptr;
  if (block > 0) {
    const Bytes packed = PackInt4(q);
    table = fake::AddTypedConstant(g, type, td, packed.data(), packed.size());
    s = Random(static_cast<size_t>(rows * cols / block), seed + 1, 0.01f, 0.1f);
    z.assign(s.size(), 0);
    fake::QuantizeBlockWise(
        table, fake::AddConstant(g, {rows, cols / block}, s), nullptr, block);
  } else {
    table = QuantConst(g, type, td, q, scales, zps, 0);
  }
  LiteRtTensor idt = TypedInput(g, kLiteRtElementTypeInt32, {4}),
               y = fake::AddTensor(g, {4, cols});
  fake::AddOp(g, kLiteRtOpCodeTflEmbeddingLookup, {idt, table}, y);
  g.outputs = {y};
  const Floats real = DequantRef(q, td, s, z, 0, block);
  Floats want;
  for (float id : ids) {
    const auto row = real.begin() + static_cast<std::ptrdiff_t>(id) * cols;
    want.insert(want.end(), row, row + cols);
  }
  Expect(name, b, g, {Wire(kLiteRtElementTypeInt32, ids)}, want);
}

// Quantized weights with fp32 activations: the weights are dequantized exactly
// and the fp32 op runs (TFLite's hybrid kernels quantize the activations
// instead, which is less exact).
void CaseHybrid(const Backend& b) {
  const LiteRtElementType kI8 = kLiteRtElementTypeInt8,
                          kU8 = kLiteRtElementTypeUInt8,
                          kI4 = kLiteRtElementTypeInt4,
                          kU4 = kLiteRtElementTypeUInt4;
  const std::vector<int64_t> z4(4, 0);
  CaseHybridFc(b, "hybrid fc int8 per-tensor", kI8, 3, 8, 4, {0.02f}, {0}, 0,
               460);
  CaseHybridFc(b, "hybrid fc int8 per-channel", kI8, 3, 8, 4, PerRow(4, 0.01f),
               z4, 0, 461);
  CaseHybridFc(b, "hybrid fc uint8 per-tensor", kU8, 3, 8, 4, {0.02f}, {128}, 0,
               462);
  CaseHybridFc(b, "hybrid fc int4 per-channel", kI4, 3, 8, 4, PerRow(4, 0.1f),
               z4, 0, 463);
  CaseHybridFc(b, "hybrid fc int4 blockwise 32", kI4, 2, 64, 3, {}, {}, 32,
               464);
  CaseHybridFc(b, "hybrid fc uint4 blockwise 32 zero points", kU4, 2, 64, 3, {},
               {}, 32, 465);
  // Large enough to become "w<i>" weight parameters instead of literals.
  CaseHybridFc(b, "hybrid fc int8 shared weight", kI8, 2, 128, 160,
               PerRow(160, 0.002f), std::vector<int64_t>(160, 0), 0, 466);
  CaseHybridFc(b, "hybrid fc int4 shared weight", kI4, 2, 128, 256,
               PerRow(256, 0.02f), std::vector<int64_t>(256, 0), 0, 467);

  const Window same{true, 1, 1, 1, 1};
  {  // CONV_2D, int8 per output channel
    LiteRtSubgraphT g;
    const Ints xd = {1, 5, 5, 3}, wd = {4, 3, 3, 3};
    const Floats q = RandomInts(Count(wd), 470, 256, -128),
                 bias = Random(4, 471), x = Random(Count(xd), 472);
    const std::vector<float> s = PerRow(4, 0.005f);
    LiteRtTensor xt = Input(g, xd), y = fake::AddTensor(g, {1, 5, 5, 4});
    fake::AddOp(g, kLiteRtOpCodeTflConv2d,
                {xt, QuantConst(g, kI8, wd, q, s, z4, 0),
                 fake::AddConstant(g, {4}, bias)},
                y, Opts(same, 0));
    g.outputs = {y};
    Expect("hybrid conv int8 per-channel", b, g, {x},
           RefConv(x, xd, DequantRef(q, wd, s, z4, 0), wd, bias, same, 0),
           1e-4f, 1e-4f);
  }
  {  // DEPTHWISE_CONV_2D, int8 per channel on the last axis
    LiteRtSubgraphT g;
    const Ints xd = {1, 5, 5, 4}, wd = {1, 3, 3, 4};
    const Floats q = RandomInts(Count(wd), 473, 256, -128),
                 x = Random(Count(xd), 474);
    const std::vector<float> s = PerRow(4, 0.005f);
    LiteRtTensor xt = Input(g, xd), y = fake::AddTensor(g, {1, 5, 5, 4});
    fake::OpOptions o = Opts(same, 0);
    o.depth_multiplier = 1;
    fake::AddOp(g, kLiteRtOpCodeTflDepthwiseConv2d,
                {xt, QuantConst(g, kI8, wd, q, s, z4, 3)}, y, o);
    g.outputs = {y};
    Expect("hybrid depthwise int8 per-channel", b, g, {x},
           RefConv(x, xd, DequantRef(q, wd, s, z4, 3), wd, {}, same, 0, 1),
           1e-4f, 1e-4f);
  }
  {  // BATCH_MATMUL with an int8 constant right-hand side
    LiteRtSubgraphT g;
    const Ints xd = {2, 4, 5}, wd = {2, 5, 3};
    const Floats q = RandomInts(Count(wd), 475, 256, -128),
                 x = Random(Count(xd), 476);
    LiteRtTensor xt = Input(g, xd), y = fake::AddTensor(g, {2, 4, 3});
    fake::AddOp(g, kLiteRtOpCodeTflBatchMatmul,
                {xt, QuantConst(g, kI8, wd, q, {0.01f}, {2})}, y);
    g.outputs = {y};
    const Floats w = DequantRef(q, wd, {0.01f}, {2}, 0);
    Floats want(24, 0.f);
    for (size_t bt = 0; bt < 2; ++bt)
      for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 3; ++j)
          for (size_t t = 0; t < 5; ++t)
            want[(bt * 4 + i) * 3 + j] +=
                x[(bt * 4 + i) * 5 + t] * w[(bt * 5 + t) * 3 + j];
    Expect("hybrid batch matmul int8", b, g, {x}, want, 1e-4f, 1e-4f);
  }
  CaseHybridLookup(b, "hybrid embedding int8 per-tensor", kI8, 6, 4, {0.03f},
                   {-1}, 0, 480);
  CaseHybridLookup(b, "hybrid embedding int8 per-row", kI8, 6, 4,
                   PerRow(6, 0.01f), {0, 1, 2, 0, -1, 3}, 0, 481);
  CaseHybridLookup(b, "hybrid embedding int4 per-row", kI4, 6, 8,
                   PerRow(6, 0.1f), std::vector<int64_t>(6, 0), 0, 482);
  CaseHybridLookup(b, "hybrid embedding int4 blockwise 32", kI4, 6, 64, {}, {},
                   32, 483);
}

// Quantized activations: the op runs in fp32 between dequantize and quantize,
// except data movement with one shared quantization, which runs on the stored
// values.
void CaseQuantized(const Backend& b) {
  const LiteRtElementType kI8 = kLiteRtElementTypeInt8,
                          kU8 = kLiteRtElementTypeUInt8,
                          kI32 = kLiteRtElementTypeInt32;
  const Ints d = {2, 6};
  {
    LiteRtSubgraphT g;
    LiteRtTensor a = QuantTensor(g, kI8, d, 0.05f, -3, true),
                 c = QuantTensor(g, kI8, d, 0.1f, 2, true);
    LiteRtTensor y = QuantTensor(g, kI8, d, 0.12f, 1, false);
    fake::AddOp(g, kLiteRtOpCodeTflAdd, {a, c}, y);
    g.outputs = {y};
    const Floats qa = RandomInts(Count(d), 500, 256, -128),
                 qc = RandomInts(Count(d), 501, 256, -128);
    const Floats ra = DequantRef(qa, d, {0.05f}, {-3}, 0),
                 rc = DequantRef(qc, d, {0.1f}, {2}, 0);
    Floats want(qa.size());
    for (size_t i = 0; i < want.size(); ++i)
      want[i] = QuantRef(static_cast<double>(ra[i]) + rc[i], 0.12f, 1, kI8);
    Expect("quantized add int8", b, g, {Wire(kI8, qa), Wire(kI8, qc)}, want,
           1.01f, 0.f);
  }
  {  // fully quantized FULLY_CONNECTED: int8 activations, per-channel int8
     // weights, int32 bias
    LiteRtSubgraphT g;
    const int m = 3, k = 8, n = 4;
    const float sx = 0.05f, so = 0.1f;
    const std::vector<float> sw = {0.01f, 0.02f, 0.015f, 0.005f};
    const std::vector<int64_t> z4(4, 0);
    std::vector<float> sb(sw.size());
    for (size_t i = 0; i < sw.size(); ++i) sb[i] = sx * sw[i];
    const Floats qx = RandomInts(static_cast<size_t>(m * k), 510, 256, -128),
                 qw = RandomInts(static_cast<size_t>(n * k), 511, 255, -127),
                 qb = RandomInts(n, 512, 2000, -1000);
    LiteRtTensor x = QuantTensor(g, kI8, {m, k}, sx, -3, true),
                 y = QuantTensor(g, kI8, {m, n}, so, 4, false);
    fake::AddOp(g, kLiteRtOpCodeTflFullyConnected,
                {x, QuantConst(g, kI8, {n, k}, qw, sw, z4, 0),
                 QuantConst(g, kI32, {n}, qb, sb, z4, 0)},
                y);
    g.outputs = {y};
    const Floats rx = DequantRef(qx, {m, k}, {sx}, {-3}, 0),
                 rw = DequantRef(qw, {n, k}, sw, z4, 0),
                 rb = DequantRef(qb, {n}, sb, z4, 0);
    const Floats real = RefFullyConnected(rx, m, k, rw, n, rb, 0);
    Floats want(real.size());
    for (size_t i = 0; i < want.size(); ++i)
      want[i] = QuantRef(real[i], so, 4, kI8);
    Expect("quantized fully connected int8", b, g, {Wire(kI8, qx)}, want, 1.01f,
           0.f);
  }
  {  // RELU on uint8 with different quantizations
    LiteRtSubgraphT g;
    LiteRtTensor x = QuantTensor(g, kU8, d, 0.1f, 128, true),
                 y = QuantTensor(g, kU8, d, 0.05f, 0, false);
    fake::AddOp(g, kLiteRtOpCodeTflRelu, {x}, y);
    g.outputs = {y};
    const Floats q = RandomInts(Count(d), 520, 256);
    const Floats r = DequantRef(q, d, {0.1f}, {128}, 0);
    Floats want(q.size());
    for (size_t i = 0; i < q.size(); ++i)
      want[i] = QuantRef(std::fmax(r[i], 0.f), 0.05f, 0, kU8);
    Expect("quantized relu uint8", b, g, {Wire(kU8, q)}, want, 1.01f, 0.f);
  }
  {  // RESHAPE then CONCATENATION sharing one quantization: the stored values
     // move unchanged
    LiteRtSubgraphT g;
    LiteRtTensor a = QuantTensor(g, kI8, {2, 6}, 0.05f, -3, true),
                 c = QuantTensor(g, kI8, {3, 2}, 0.05f, -3, true);
    LiteRtTensor r = QuantTensor(g, kI8, {6, 2}, 0.05f, -3, false),
                 y = QuantTensor(g, kI8, {9, 2}, 0.05f, -3, false);
    fake::AddOp(g, kLiteRtOpCodeTflReshape, {a}, r);
    fake::OpOptions o;
    o.axis = 0;
    fake::AddOp(g, kLiteRtOpCodeTflConcatenation, {r, c}, y, o);
    g.outputs = {y};
    const Floats qa = RandomInts(12, 530, 256, -128),
                 qc = RandomInts(6, 531, 256, -128);
    Floats want = qa;
    want.insert(want.end(), qc.begin(), qc.end());
    Expect("quantized reshape concat raw", b, g, {Wire(kI8, qa), Wire(kI8, qc)},
           want, 0.f, 0.f);
  }
  {  // PAD of a quantized tensor pads with the zero point
    LiteRtSubgraphT g;
    LiteRtTensor x = QuantTensor(g, kI8, {2, 3}, 0.05f, -7, true),
                 y = QuantTensor(g, kI8, {2, 5}, 0.05f, -7, false);
    fake::AddOp(g, kLiteRtOpCodeTflPad,
                {x, fake::AddInt32Constant(g, {2, 2}, {0, 0, 1, 1})}, y);
    g.outputs = {y};
    Expect("quantized pad int8 zero point", b, g,
           {Wire(kI8, {1, 2, 3, 4, 5, 6})}, {-7, 1, 2, 3, -7, -7, 4, 5, 6, -7},
           0.f, 0.f);
  }
  {  // MAX_POOL_2D on int8
    LiteRtSubgraphT g;
    const Ints xd = {1, 4, 4, 2};
    const Window valid2{false, 2, 2, 1, 1};
    LiteRtTensor x = QuantTensor(g, kI8, xd, 0.05f, -3, true),
                 y = QuantTensor(g, kI8, {1, 2, 2, 2}, 0.05f, -3, false);
    fake::OpOptions o = Opts(valid2, 0);
    o.filter_h = o.filter_w = 2;
    fake::AddOp(g, kLiteRtOpCodeTflMaxPool2d, {x}, y, o);
    g.outputs = {y};
    const Floats q = RandomInts(Count(xd), 540, 256, -128);
    Expect("quantized max pool int8", b, g, {Wire(kI8, q)},
           RefPool(q, xd, 2, 2, valid2, false, 0), 0.f, 0.f);
  }
}

void CaseQuantRejections(const Backend& b) {
  auto selected = [&](LiteRtSubgraphT& g) {
    LiteRtOpListT list;
    REQUIRE_OK(b.plugin_api->compiler_plugin_partition(b.plugin, b.soc.c_str(),
                                                       &g, &list));
    return list.ops.size();
  };
  const LiteRtElementType kI8 = kLiteRtElementTypeInt8,
                          kI4 = kLiteRtElementTypeInt4,
                          kFp8 = kLiteRtElementTypeFloat8E4M3FN;
  const Floats nibbles = {1, 2, 3, 4, 5, 6, 7, -8};
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {4}), y = fake::AddTensor(g, {4});
    fake::AddOp(g, kLiteRtOpCodeTflFakeQuant, {x}, y);
    CHECK(selected(g) ==
          0);  // FAKE_QUANT: the host has no getter for min, max and num_bits
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = QuantTensor(g, kI4, {4}, 0.1f, 0, true),
                 y = fake::AddTensor(g, {4});
    fake::AddOp(g, kLiteRtOpCodeTflDequantize, {x}, y);
    CHECK(selected(g) == 0);  // int4 only as packed constants
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 4}), y = fake::AddTensor(g, {2, 4});
    fake::AddOp(g, kLiteRtOpCodeTflAdd,
                {x, QuantConst(g, kI4, {2, 4}, nibbles, {0.1f}, {0})}, y);
    CHECK(selected(g) == 0);  // int4 operands only for the weight-taking ops
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor y = fake::AddTypedTensor(g, kI8, {2, 4});
    fake::AddOp(g, kLiteRtOpCodeTflCast,
                {QuantConst(g, kI4, {2, 4}, nibbles, {0.1f}, {0})}, y);
    CHECK(selected(g) == 0);  // CAST of int4
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = TypedInput(g, kFp8, {4}), c = TypedInput(g, kFp8, {4}),
                 y = fake::AddTypedTensor(g, kFp8, {4});
    fake::AddOp(g, kLiteRtOpCodeTflAdd, {x, c}, y);
    CHECK(selected(g) == 0);  // fp8 arithmetic
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = QuantTensor(g, kI8, {2, 3}, 0.05f, -3, true),
                 y = QuantTensor(g, kI8, {2, 5}, 0.1f, 0, false);
    fake::AddOp(g, kLiteRtOpCodeTflPadv2,
                {x, fake::AddInt32Constant(g, {2, 2}, {0, 0, 1, 1}),
                 TypedConst(g, kI8, {}, {0})},
                y);
    CHECK(selected(g) == 0);  // PADV2 that requantizes
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 4}), y = fake::AddTensor(g, {2, 3});
    fake::AddOp(g, kLiteRtOpCodeTflFullyConnected,
                {x, TypedConst(g, kI8, {3, 4}, Floats(12, 1.f))}, y);
    CHECK(selected(g) == 0);  // int8 weights without quantization
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {4}), y = fake::AddTensor(g, {4});
    fake::AddOp(g, kLiteRtOpCodeTflQuantize, {x}, y);
    CHECK(selected(g) == 0);  // QUANTIZE to an unquantized float
  }
}

// ---- Op coverage: custom LLM ops, the remaining TFLite ops and StableHLO ops
// ----

// The FlexBuffer map {"mode": mode, "state_dtype": dtype} as
// flexbuffers::Builder writes it with one-byte widths: key strings, the string
// value, the sorted keys vector, the map (keys offset, keys width, size,
// values, value types) and the root (offset, type, width).
Bytes GdnOptions(int mode, const std::string& dtype) {
  Bytes b;
  auto put = [&](const std::string& s) {
    b.insert(b.end(), s.begin(), s.end());
    b.push_back(0);
  };
  put("mode");         // at 0
  put("state_dtype");  // at 5
  b.push_back(static_cast<uint8_t>(dtype.size()));
  const size_t str = b.size();
  put(dtype);
  b.push_back(2);
  const size_t keys = b.size();
  b.push_back(static_cast<uint8_t>(keys));
  b.push_back(static_cast<uint8_t>(keys + 1 - 5));
  const size_t map = b.size() + 3;
  b.push_back(static_cast<uint8_t>(map - 3 - keys));
  b.push_back(1);
  b.push_back(2);
  b.push_back(static_cast<uint8_t>(mode));
  b.push_back(static_cast<uint8_t>(map + 1 - str));
  b.push_back(1 << 2);  // FBT_INT
  b.push_back(5 << 2);  // FBT_STRING
  b.push_back(static_cast<uint8_t>(b.size() - map));
  b.push_back(9 << 2);  // FBT_MAP
  b.push_back(1);
  return b;
}

// A width-1 FlexBuffer map. kind 0 is an int (indirect when it does not fit in
// a byte), 1 a bool, 2 a float32. Keys are stored in sorted order, which is how
// FlexBuffers writes a map.
struct FlexField {
  std::string key;
  int kind = 0;
  int64_t i = 0;
  float f = 0;
};
Bytes FlexAttrs(std::vector<FlexField> fields) {
  std::sort(
      fields.begin(), fields.end(),
      [](const FlexField& a, const FlexField& b) { return a.key < b.key; });
  Bytes b;
  std::vector<size_t> key_at, val_at(fields.size(), 0);
  std::vector<char> indirect(fields.size(), 0);
  for (const FlexField& f : fields) {
    key_at.push_back(b.size());
    b.insert(b.end(), f.key.begin(), f.key.end());
    b.push_back(0);
  }
  for (size_t i = 0; i < fields.size(); ++i) {
    const bool big =
        fields[i].kind == 0 && (fields[i].i < 0 || fields[i].i > 255);
    if (fields[i].kind != 2 && !big) continue;
    indirect[i] = 1;
    val_at[i] = b.size();
    uint32_t bits = 0;
    if (fields[i].kind == 2) {
      std::memcpy(&bits, &fields[i].f, 4);
    } else {
      bits = static_cast<uint32_t>(static_cast<int32_t>(fields[i].i));
    }
    for (int k = 0; k < 4; ++k)
      b.push_back(static_cast<uint8_t>((bits >> (8 * k)) & 0xff));
  }
  const size_t keys = b.size();
  for (size_t i = 0; i < fields.size(); ++i)
    b.push_back(static_cast<uint8_t>((keys + i) - key_at[i]));
  const size_t map = b.size() + 3;
  b.push_back(static_cast<uint8_t>(map - 3 - keys));
  b.push_back(1);
  b.push_back(static_cast<uint8_t>(fields.size()));
  for (size_t i = 0; i < fields.size(); ++i) {
    b.push_back(indirect[i] ? static_cast<uint8_t>((map + i) - val_at[i])
                            : static_cast<uint8_t>(fields[i].i));
  }
  for (size_t i = 0; i < fields.size(); ++i) {
    if (fields[i].kind == 1)
      b.push_back(static_cast<uint8_t>(26 << 2));
    else if (!indirect[i])
      b.push_back(static_cast<uint8_t>(1 << 2));
    else
      b.push_back(static_cast<uint8_t>(fields[i].kind == 2 ? ((8 << 2) | 2)
                                                           : ((6 << 2) | 2)));
  }
  const size_t end = b.size();
  b.push_back(static_cast<uint8_t>(end - map));
  b.push_back(static_cast<uint8_t>(9 << 2));
  b.push_back(1);
  return b;
}
FlexField FInt(const char* key, int64_t v) { return {key, 0, v, 0}; }
FlexField FBool(const char* key, bool v) { return {key, 1, v ? 1 : 0, 0}; }
FlexField FReal(const char* key, float v) { return {key, 2, 0, v}; }

void AddComposite(LiteRtSubgraphT& g, const std::string& name,
                  const Bytes& attrs, const std::vector<LiteRtTensor>& ins,
                  const std::vector<LiteRtTensor>& outs) {
  fake::OpOptions o;
  o.composite_name = name;
  o.composite_attributes = attrs;
  fake::AddMultiOutputOp(g, kLiteRtOpCodeShloComposite, ins, outs, o);
}

// The reference kernel's recurrent form, per head: S *= exp(min(g, 0)); delta =
// (v - S^T k) * max(beta, 0); S += k delta^T; out = S^T q. Steps at or beyond
// valid_len leave S alone and output 0. Key head h / (H / Hk) serves head h.
void RefGatedDelta(const Floats& q, const Floats& k, const Floats& v,
                   const Floats& beta, const Floats& g, Floats state,
                   const Ints& valid, const Ints& dims, Floats* out,
                   Floats* new_state) {
  const int nb = dims[0], nh = dims[1], nhk = dims[2], n = dims[3],
            dk = dims[4], dv = dims[5];
  out->assign(static_cast<size_t>(nb) * nh * n * dv, 0.f);
  std::vector<float> delta(static_cast<size_t>(dv));
  for (int b = 0; b < nb; ++b)
    for (int h = 0; h < nh; ++h) {
      float* s = &state[static_cast<size_t>(b * nh + h) * dk * dv];
      const int hk = h / (nh / nhk);
      for (int t = 0; t < n; ++t) {
        if (!valid.empty() && t >= valid[b]) continue;
        const size_t bt = static_cast<size_t>(b * nh + h) * n + t;
        const float decay = g[bt] <= 0.f ? std::exp(g[bt]) : 1.f,
                    bv = std::max(beta[bt], 0.f);
        const float* kt = &k[(static_cast<size_t>(b * nhk + hk) * n + t) * dk];
        const float* qt = &q[(static_cast<size_t>(b * nhk + hk) * n + t) * dk];
        for (int i = 0; i < dk * dv; ++i) s[i] *= decay;
        for (int j = 0; j < dv; ++j) {
          float kv = 0.f;
          for (int i = 0; i < dk; ++i) kv += s[i * dv + j] * kt[i];
          delta[j] = (v[bt * dv + j] - kv) * bv;
        }
        for (int i = 0; i < dk; ++i)
          for (int j = 0; j < dv; ++j) s[i * dv + j] += kt[i] * delta[j];
        for (int j = 0; j < dv; ++j) {
          float o = 0.f;
          for (int i = 0; i < dk; ++i) o += s[i * dv + j] * qt[i];
          (*out)[bt * dv + j] = o;
        }
      }
    }
  *new_state = std::move(state);
}

// dims = {B, H, Hk, N, Dk, Dv}. A non-empty `valid` adds valid_len (float with
// +0.5 when `float_len`, which the kernel truncates).
void CaseGatedDelta(const Backend& b, const char* name, int mode,
                    const Ints& dims, const Ints& valid, bool float_len,
                    uint32_t seed, float tol) {
  const int nb = dims[0], nh = dims[1], nhk = dims[2], n = dims[3],
            dk = dims[4], dv = dims[5];
  const Ints qd = {nb, nhk, n, dk}, vd = {nb, nh, n, dv}, gd = {nb, nh, n},
             sd = {nb, nh, dk, dv};
  LiteRtSubgraphT g;
  std::vector<LiteRtTensor> ins = {Input(g, qd), Input(g, qd), Input(g, vd),
                                   Input(g, gd), Input(g, gd), Input(g, sd)};
  const Floats q = Random(Count(qd), seed, -0.5f, 0.5f),
               k = Random(Count(qd), seed + 1, -0.5f, 0.5f),
               v = Random(Count(vd), seed + 2),
               beta = Random(Count(gd), seed + 3, -0.2f, 1.f),
               gate = Random(Count(gd), seed + 4, -0.6f, 0.1f),
               s0 = Random(Count(sd), seed + 5, -0.5f, 0.5f);
  std::vector<Floats> in = {q, k, v, beta, gate, s0};
  if (!valid.empty()) {
    const LiteRtElementType t = float_len ? kF32 : kI32;
    ins.push_back(TypedInput(g, t, {nb}));
    Floats lens(valid.begin(), valid.end());
    if (float_len) {
      for (float& l : lens) l += 0.5f;
    }
    in.push_back(Wire(t, lens));
  }
  LiteRtTensor out = fake::AddTensor(g, vd), state = fake::AddTensor(g, sd);
  fake::OpOptions o;
  o.custom_code = "gated_delta_update";
  o.custom_options = GdnOptions(mode, "float32");
  fake::AddMultiOutputOp(g, kLiteRtOpCodeTflCustom, ins, {out, state}, o);
  g.outputs = {out, state};
  Floats want_out, want_state;
  RefGatedDelta(q, k, v, beta, gate, s0, valid, dims, &want_out, &want_state);
  ExpectAll(name, b, g, in, {want_out, want_state}, tol, tol);
}

// gdn_tril_inv: (I - strictly_lower(x))^-1 + upper_with_diagonal(x), the
// inverse by forward substitution.
void CaseTrilInv(const Backend& b, const char* name, const Ints& d,
                 uint32_t seed) {
  LiteRtSubgraphT g;
  LiteRtTensor x = Input(g, d), y = fake::AddTensor(g, d);
  fake::OpOptions o;
  o.custom_code = "custom_call.gdn_tril_inv";
  fake::AddOp(g, kLiteRtOpCodeTflCustom, {x}, y, o);
  g.outputs = {y};
  const Floats xv = Random(Count(d), seed, -0.5f, 0.5f);
  const int c = d.back();
  Floats want(xv.size());
  std::vector<double> inv(static_cast<size_t>(c * c));
  for (size_t m = 0; m < xv.size() / static_cast<size_t>(c * c); ++m) {
    const float* a = &xv[m * c * c];
    for (int i = 0; i < c; ++i)
      for (int j = 0; j < c; ++j) {
        double s = i == j ? 1.0 : 0.0;
        for (int l = 0; l < i; ++l) s += a[i * c + l] * inv[l * c + j];
        inv[i * c + j] = s;
      }
    for (int i = 0; i < c; ++i)
      for (int j = 0; j < c; ++j)
        want[m * c * c + i * c + j] =
            static_cast<float>(inv[i * c + j] + (j >= i ? a[i * c + j] : 0.f));
  }
  Expect(name, b, g, {xv}, want, 1e-4f, 1e-4f);
}

void CaseLrn(const Backend& b, const char* name, const Ints& d, int radius,
             float bias, float alpha, float beta, uint32_t seed) {
  LiteRtSubgraphT g;
  LiteRtTensor x = Input(g, d), y = fake::AddTensor(g, d);
  fake::OpOptions o;
  o.radius = radius, o.bias = bias, o.alpha = alpha, o.beta = beta;
  fake::AddOp(g, kLiteRtOpCodeTflLocalResponseNormalization, {x}, y, o);
  g.outputs = {y};
  const Floats xv = Random(Count(d), seed);
  const int c = d.back();
  Floats want(xv.size());
  for (size_t i = 0; i < xv.size(); ++i) {
    const int ch = static_cast<int>(i % c);
    float sum = 0.f;
    for (int j = std::max(0, ch - radius); j <= std::min(c - 1, ch + radius);
         ++j)
      sum += xv[i - ch + j] * xv[i - ch + j];
    want[i] = xv[i] * std::pow(bias + alpha * sum, -beta);
  }
  Expect(name, b, g, {xv}, want, 1e-5f, 1e-4f);
}

// DILATE of a [rows, cols] tensor; the padding value is an input unless
// `value_const`.
void CaseDilate(const Backend& b, const char* name, LiteRtElementType type,
                const Ints& xd, const std::vector<int32_t>& dil, float value,
                bool value_const, uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints od = {(xd[0] - 1) * dil[0] + 1, (xd[1] - 1) * dil[1] + 1};
  LiteRtTensor x = TypedInput(g, type, xd), k = Int32Vector(g, dil);
  LiteRtTensor v =
      value_const ? TypedConst(g, type, {}, {value}) : TypedInput(g, type, {});
  LiteRtTensor y = fake::AddTypedTensor(g, type, od);
  fake::AddOp(g, kLiteRtOpCodeTflDilate, {x, k, v}, y);
  g.outputs = {y};
  const Floats xv = type == kF32 ? Random(Count(xd), seed)
                                 : RandomInts(Count(xd), seed, 50, -25);
  Floats want(Count(od), value);
  for (int i = 0; i < xd[0]; ++i)
    for (int j = 0; j < xd[1]; ++j)
      want[(i * dil[0]) * od[1] + j * dil[1]] = xv[i * xd[1] + j];
  std::vector<Floats> in = {Wire(type, xv)};
  if (!value_const) in.push_back(Wire(type, {value}));
  Expect(name, b, g, in, want);
}

struct Window3 {
  bool same = true;
  int s[3] = {1, 1, 1}, d[3] = {1, 1, 1};  // depth, height, width
};

fake::OpOptions Opts3(const Window3& w, uint32_t act) {
  fake::OpOptions o;
  o.padding = w.same ? 0 : 1;
  o.stride_d = w.s[0], o.stride_h = w.s[1], o.stride_w = w.s[2];
  o.dilation_d = w.d[0], o.dilation_h = w.d[1], o.dilation_w = w.d[2];
  o.fused_activation = act;
  return o;
}

// CONV_3D (filter [KD, KH, KW, I, O]) or CONV_3D_TRANSPOSE (filter [KD, KH, KW,
// O, I], `xd` is then the output's dims and the input's are derived).
void CaseConv3d(const Backend& b, const char* name, bool transpose,
                const Ints& xd, const Ints& wd, bool bias, const Window3& win,
                uint32_t act, uint32_t seed) {
  const int oc = transpose ? wd[3] : wd[4], ic = transpose ? wd[4] : wd[3];
  Ints id = {xd[0], 0, 0, 0, ic}, od = {xd[0], 0, 0, 0, oc}, pad(3);
  for (int i = 0; i < 3; ++i) {
    const int big = xd[1 + i],
              small = OutSize(win.same, big, wd[i], win.s[i], win.d[i]);
    (transpose ? id : od)[1 + i] = small;
    (transpose ? od : id)[1 + i] = big;
    pad[i] = PadBefore(win.same, big, wd[i], win.s[i], win.d[i]);
  }
  LiteRtSubgraphT g;
  const Floats xv = Random(Count(id), seed), wv = Random(Count(wd), seed + 1),
               bv = Random(oc, seed + 2);
  LiteRtTensor w = fake::AddConstant(g, wd, wv), y = fake::AddTensor(g, od);
  std::vector<LiteRtTensor> ins;
  if (transpose)
    ins.push_back(fake::AddInt32Constant(
        g, {5}, std::vector<int32_t>(od.begin(), od.end())));
  ins.push_back(w);
  ins.insert(transpose ? ins.end() : ins.begin(), Input(g, id));
  if (bias) ins.push_back(fake::AddConstant(g, {oc}, bv));
  fake::AddOp(
      g, transpose ? kLiteRtOpCodeTflConv3dTranspose : kLiteRtOpCodeTflConv3d,
      ins, y, Opts3(win, act));
  g.outputs = {y};
  // Both directions pair input position p with output position q = p * s - pad
  // + k * d (transpose) or input p = q * s - pad + k * d (forward).
  Floats want(Count(od), 0.f);
  const Ints& from = transpose ? id : od;
  const Ints& to = transpose ? od : id;
  for (int n = 0; n < xd[0]; ++n)
    for (int a = 0; a < from[1]; ++a)
      for (int bb = 0; bb < from[2]; ++bb)
        for (int cc = 0; cc < from[3]; ++cc)
          for (int ka = 0; ka < wd[0]; ++ka)
            for (int kb = 0; kb < wd[1]; ++kb)
              for (int kc = 0; kc < wd[2]; ++kc) {
                const int pa = a * win.s[0] - pad[0] + ka * win.d[0],
                          pb = bb * win.s[1] - pad[1] + kb * win.d[1],
                          pc = cc * win.s[2] - pad[2] + kc * win.d[2];
                if (pa < 0 || pb < 0 || pc < 0 || pa >= to[1] || pb >= to[2] ||
                    pc >= to[3])
                  continue;
                const Ints xp =
                    transpose ? Ints{n, a, bb, cc} : Ints{n, pa, pb, pc};
                const Ints op =
                    transpose ? Ints{n, pa, pb, pc} : Ints{n, a, bb, cc};
                for (int o = 0; o < oc; ++o)
                  for (int i = 0; i < ic; ++i) {
                    const size_t wi =
                        ((static_cast<size_t>(ka * wd[1] + kb) * wd[2] + kc) *
                             wd[3] +
                         (transpose ? o : i)) *
                            wd[4] +
                        (transpose ? i : o);
                    want[Flat({op[0], op[1], op[2], op[3], o}, od)] +=
                        xv[Flat({xp[0], xp[1], xp[2], xp[3], i}, id)] * wv[wi];
                  }
              }
  for (size_t i = 0; i < want.size(); ++i)
    want[i] = Activate(want[i] + (bias ? bv[i % oc] : 0.f), act);
  Expect(name, b, g, {xv}, want, 1e-4f, 1e-4f);
}

// SPARSE_TO_DENSE with runtime indices ([n, rank], or [n] for rank 1) and
// values; the default is a constant.
void CaseSparseToDense(const Backend& b, const char* name,
                       LiteRtElementType index_type, const Ints& od,
                       const std::vector<Ints>& indices, bool scalar_value,
                       float fill) {
  LiteRtSubgraphT g;
  const int n = static_cast<int>(indices.size()),
            r = static_cast<int>(od.size());
  const Ints id = r == 1 ? Ints{n} : Ints{n, r};
  Floats iv;
  for (const Ints& c : indices) iv.insert(iv.end(), c.begin(), c.end());
  const Floats vv = scalar_value ? Floats{2.5f} : Random(n, 7);
  LiteRtTensor idx = TypedInput(g, index_type, id);
  LiteRtTensor shape =
      TypedConst(g, index_type, {r}, Floats(od.begin(), od.end()));
  LiteRtTensor values =
      scalar_value ? TypedConst(g, kF32, {}, vv) : Input(g, {n});
  LiteRtTensor def = TypedConst(g, kF32, {}, {fill}),
               y = fake::AddTensor(g, od);
  fake::AddOp(g, kLiteRtOpCodeTflSparseToDense, {idx, shape, values, def}, y);
  g.outputs = {y};
  Floats want(Count(od), fill);
  for (int i = 0; i < n; ++i)
    want[Flat(indices[i], od)] = vv[scalar_value ? 0 : i];
  std::vector<Floats> in = {Wire(index_type, iv)};
  if (!scalar_value) in.push_back(vv);
  Expect(name, b, g, in, want);
}

// Hard NMS as TFLite's reference kernel: candidates above the score threshold
// by descending score, each kept unless its IoU with a kept box reaches the IoU
// threshold; results padded with 0.
void CaseNms(const Backend& b, const char* name, bool v5, int n, int m,
             float iou_thr, float score_thr, uint32_t seed) {
  const Floats c = Random(n * 2, seed, 0.f, 1.f),
               s = Random(n * 2, seed + 1, 0.1f, 0.4f),
               scores = Random(n, seed + 2, 0.f, 1.f);
  Floats boxes;
  for (int i = 0; i < n; ++i) {
    const float lo_y = c[2 * i] - s[2 * i], lo_x = c[2 * i + 1] - s[2 * i + 1],
                hi_y = c[2 * i] + s[2 * i], hi_x = c[2 * i + 1] + s[2 * i + 1];
    if (i % 2) {
      boxes.insert(boxes.end(),
                   {hi_y, hi_x, lo_y, lo_x});  // corners in either order
    } else {
      boxes.insert(boxes.end(), {lo_y, lo_x, hi_y, hi_x});
    }
  }
  auto iou = [&](int i, int j) {
    const float* p = &boxes[i * 4];
    const float* q = &boxes[j * 4];
    const float ai = (std::max(p[0], p[2]) - std::min(p[0], p[2])) *
                     (std::max(p[1], p[3]) - std::min(p[1], p[3]));
    const float aj = (std::max(q[0], q[2]) - std::min(q[0], q[2])) *
                     (std::max(q[1], q[3]) - std::min(q[1], q[3]));
    if (ai <= 0 || aj <= 0) return 0.f;
    const float h =
        std::max(std::min(std::max(p[0], p[2]), std::max(q[0], q[2])) -
                     std::max(std::min(p[0], p[2]), std::min(q[0], q[2])),
                 0.f);
    const float w =
        std::max(std::min(std::max(p[1], p[3]), std::max(q[1], q[3])) -
                     std::max(std::min(p[1], p[3]), std::min(q[1], q[3])),
                 0.f);
    return h * w / (ai + aj - h * w);
  };
  std::vector<int> order;
  for (int i = 0; i < n; ++i) {
    if (scores[i] > score_thr) order.push_back(i);
  }
  std::sort(order.begin(), order.end(),
            [&](int i, int j) { return scores[i] > scores[j]; });
  Floats sel(m, 0.f), kept(m, 0.f);
  int count = 0;
  for (int i : order) {
    if (count == m) break;
    bool keep = true;
    for (int j = 0; j < count; ++j)
      keep = keep && iou(i, static_cast<int>(sel[j])) < iou_thr;
    if (!keep) continue;
    sel[count] = static_cast<float>(i);
    kept[count++] = scores[i];
  }
  LiteRtSubgraphT g;
  std::vector<LiteRtTensor> ins = {
      Input(g, {n, 4}), Input(g, {n}), fake::AddInt32Constant(g, {}, {m}),
      Input(g, {}), TypedConst(g, kF32, {}, {score_thr})};
  std::vector<LiteRtTensor> outs = {fake::AddTypedTensor(g, kI32, {m})};
  std::vector<Floats> want = {sel};
  if (v5) {
    ins.push_back(TypedConst(g, kF32, {}, {0.f}));
    outs.push_back(fake::AddTensor(g, {m}));
    want.push_back(kept);
  }
  outs.push_back(fake::AddTypedTensor(g, kI32, {}));
  want.push_back({static_cast<float>(count)});
  fake::AddMultiOutputOp(g,
                         v5 ? kLiteRtOpCodeTflNonMaxSuppressionV5
                            : kLiteRtOpCodeTflNonMaxSuppressionV4,
                         ins, outs);
  g.outputs = outs;
  ExpectAll(name, b, g, {boxes, scores, {iou_thr}}, want);
}

// The odml composites a Qwen3.5 export emits. Each case is one composite, so a
// pass means the plugin selected it and the lowering matches the export's
// formula.
void CaseComposites(const Backend& b) {
  auto silu = [](float x) { return x / (1.f + std::exp(-x)); };
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {1, 1, 4}), w = Input(g, {4}),
                 y = fake::AddTensor(g, {1, 1, 4});
    AddComposite(g, "odml.rms_norm", FlexAttrs({FReal("epsilon", 0.01f)}),
                 {x, w}, {y});
    g.outputs = {y};
    const Floats xv = {1, 2, 3, 4}, wv = {1, 1, 1, 2};
    float mean = 0;
    for (float v : xv) mean += v * v;
    mean /= 4.f;
    const float inv = 1.f / std::sqrt(mean + 0.01f);
    Floats want(4);
    for (int i = 0; i < 4; ++i) want[i] = xv[i] * inv * wv[i];
    Expect("composite rms_norm", b, g, {xv, wv}, want, 1e-5f);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {1, 1, 4}), y = fake::AddTensor(g, {1, 1, 2});
    AddComposite(g, "odml.swiglu", FlexAttrs({FInt("gate_size", 2)}), {x}, {y});
    g.outputs = {y};
    const Floats xv = {0.5f, -1.f, 2.f, 3.f};
    Expect("composite swiglu", b, g, {xv},
           {silu(xv[0]) * xv[2], silu(xv[1]) * xv[3]}, 1e-5f);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {1, 1, 2}), st = Input(g, {1, 2, 2}),
                 w = Input(g, {1, 3, 2});
    LiteRtTensor y = fake::AddTensor(g, {1, 1, 2}),
                 ns = fake::AddTensor(g, {1, 2, 2});
    AddComposite(g, "odml.short_conv_step",
                 FlexAttrs({FInt("conv_L_cache", 3), FBool("is_gated", false),
                            FBool("use_silu", true)}),
                 {x, st, w}, {y, ns});
    g.outputs = {y, ns};
    const Floats xv = {0.5f, -0.25f}, sv = {0.1f, 0.2f, 0.3f, 0.4f},
                 wv = {1.f, 0.5f, -1.f, 0.25f, 0.5f, -0.5f};
    Floats conv(2);
    for (int c = 0; c < 2; ++c) {
      conv[c] = sv[c] * wv[c] + sv[2 + c] * wv[2 + c] + xv[c] * wv[4 + c];
    }
    ExpectAll("composite short_conv_step", b, g, {xv, sv, wv},
              {{silu(conv[0]), silu(conv[1])}, {sv[2], sv[3], xv[0], xv[1]}},
              1e-5f, 2e-4f);
  }
  {  // bf16 around the composite, as the exports have it: widened in, narrowed
     // out
    LiteRtSubgraphT g;
    LiteRtTensor x = TypedInput(g, kLiteRtElementTypeBFloat16, {1, 1, 4});
    LiteRtTensor y =
        fake::AddTypedTensor(g, kLiteRtElementTypeBFloat16, {1, 1, 2});
    AddComposite(g, "odml.swiglu", FlexAttrs({FInt("gate_size", 2)}), {x}, {y});
    g.outputs = {y};
    const Floats xv = {0.5f, -1.f, 2.f, 3.f};
    Expect("composite swiglu bf16", b, g,
           {Wire(kLiteRtElementTypeBFloat16, xv)},
           {silu(xv[0]) * xv[2], silu(xv[1]) * xv[3]}, 2e-2f, 2e-2f);
  }
  {  // a prefill chunk: T tokens and the number of valid ones (the new state
     // ends at the last valid)
    LiteRtSubgraphT g;
    const int t = 3, c = 2, k = 3;
    LiteRtTensor x = Input(g, {1, t, c}), st = Input(g, {1, k - 1, c}),
                 w = Input(g, {1, k, c});
    LiteRtTensor n = TypedInput(g, kI32, {1});
    LiteRtTensor y = fake::AddTensor(g, {1, t, c}),
                 ns = fake::AddTensor(g, {1, k - 1, c});
    AddComposite(g, "odml.short_conv_step",
                 FlexAttrs({FInt("conv_L_cache", k), FBool("is_gated", false),
                            FBool("use_silu", true)}),
                 {x, st, w, n}, {y, ns});
    g.outputs = {y, ns};
    const Floats xv = Random(t * c, 21, -1.f, 1.f),
                 sv = Random((k - 1) * c, 22, -1.f, 1.f),
                 wv = Random(k * c, 23, -1.f, 1.f);
    Floats ext = sv;
    ext.insert(ext.end(), xv.begin(), xv.end());  // rows: state, then x
    Floats yw(t * c);
    for (int r = 0; r < t; ++r)
      for (int ch = 0; ch < c; ++ch) {
        float acc = 0;
        for (int i = 0; i < k; ++i)
          acc += ext[(r + i) * c + ch] * wv[i * c + ch];
        yw[r * c + ch] = silu(acc);
      }
    for (int valid : {t, 2, 0}) {
      Floats nsw;
      for (int i = 0; i < k - 1; ++i)
        for (int ch = 0; ch < c; ++ch) nsw.push_back(ext[(valid + i) * c + ch]);
      Floats ywv = yw;  // tokens after the valid ones still produce outputs;
                        // only the state stops
      ExpectAll("composite short_conv_step chunk", b, g,
                {xv, sv, wv, Wire(kI32, {static_cast<float>(valid)})},
                {ywv, nsw}, 1e-5f, 2e-4f);
    }
  }
  {  // two query rows over stacked heads: the [1, 1, T, S] mask is repeated for
     // each head
    LiteRtSubgraphT g;
    const int t = 2, s = 3, d = 4, heads = 2;
    LiteRtTensor q = Input(g, {1, heads, t, d}), k = Input(g, {1, 1, s, d}),
                 v = Input(g, {1, 1, d, s});
    LiteRtTensor mask = TypedInput(g, kBool, {1, 1, t, s}),
                 param = TypedInput(g, kI32, {2});
    LiteRtTensor y = fake::AddTensor(g, {1, heads, t, d});
    AddComposite(g, "odml.sdpa_transposed",
                 FlexAttrs({FInt("k_ts_idx", 2), FInt("v_ts_idx", 3),
                            FBool("is_causal", true)}),
                 {q, k, v, mask, param}, {y});
    g.outputs = {y};
    const Floats qv = Random(heads * t * d, 31, -1.f, 1.f),
                 kv = Random(s * d, 32, -0.5f, 0.5f),
                 vv = Random(d * s, 33, -0.5f, 0.5f);
    const float maskv[t][s] = {{1, 0, 0}, {1, 1, 0}};
    Floats want(heads * t * d);
    for (int h = 0; h < heads; ++h)
      for (int r = 0; r < t; ++r) {
        float row[s], mx = -1e30f, sum = 0;
        for (int j = 0; j < s; ++j) {
          float dot = 0;
          for (int e = 0; e < d; ++e)
            dot += qv[(h * t + r) * d + e] * kv[j * d + e];
          row[j] = maskv[r][j] ? dot : -10000.f;
          mx = std::max(mx, row[j]);
        }
        for (float& x : row) {
          x = std::exp(x - mx);
          sum += x;
        }
        for (int e = 0; e < d; ++e) {
          float acc = 0;
          for (int j = 0; j < s; ++j) acc += row[j] / sum * vv[e * s + j];
          want[(h * t + r) * d + e] = acc;
        }
      }
    Expect("composite sdpa_transposed rows", b, g,
           {qv, kv, vv, Wire(kBool, {1, 0, 0, 1, 1, 0}), Wire(kI32, {0, 1})},
           want, 1e-4f, 1e-4f);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor ku = Input(g, {1, 1, 1, 2}), vu = Input(g, {1, 1, 1, 2}),
                 rt = TypedInput(g, kI32, {1, 1, 1, 2});
    LiteRtTensor kc = Input(g, {1, 1, 4, 2}), vc = Input(g, {1, 1, 2, 4});
    LiteRtTensor ki = TypedInput(g, kI32, {4}), vi = TypedInput(g, kI32, {4});
    LiteRtTensor ko = fake::AddTensor(g, {1, 1, 4, 2}),
                 vo = fake::AddTensor(g, {1, 1, 2, 4});
    AddComposite(g, "odml.cache_update",
                 FlexAttrs({FInt("cache_size", 4), FInt("head_size", 2),
                            FBool("is_ring_buffer", false)}),
                 {ku, vu, rt, kc, vc, ki, vi}, {ko, vo});
    g.outputs = {ko, vo};
    const Floats kuv = {3.f, 4.f}, vuv = {5.f, 6.f}, kcv = Random(8, 7),
                 vcv = Random(8, 8);
    Floats kw = kcv, vw = vcv;
    kw[2 * 2] = kuv[0];
    kw[2 * 2 + 1] = kuv[1];  // time axis 2, position 2
    vw[2] = vuv[0];
    vw[6] = vuv[1];  // cache [1,1,2,4], value time on axis 3 at position 2, one
                     // row per channel
    ExpectAll("composite cache_update", b, g,
              {kuv, vuv, Wire(kI32, {0, 0}), kcv, vcv, Wire(kI32, {0, 0, 2, 0}),
               Wire(kI32, {0, 0, 0, 2})},
              {kw, vw});
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor q = Input(g, {1, 2, 1, 4}), k = Input(g, {1, 1, 3, 4}),
                 v = Input(g, {1, 1, 4, 3});
    LiteRtTensor mask = TypedInput(g, kBool, {1, 1, 1, 3}),
                 param = TypedInput(g, kI32, {2});
    LiteRtTensor y = fake::AddTensor(g, {1, 2, 1, 4});
    AddComposite(g, "odml.sdpa_transposed",
                 FlexAttrs({FInt("k_ts_idx", 2), FInt("v_ts_idx", 3),
                            FBool("is_causal", true)}),
                 {q, k, v, mask, param}, {y});
    g.outputs = {y};
    const Floats qv = {1, 0, 0, 0, 0, 1, 0, 0}, kv = Random(12, 9, -0.5f, 0.5f),
                 vv = Random(12, 10, -0.5f, 0.5f);
    const float maskv[3] = {1, 1, 0};
    Floats want(8);
    for (int h = 0; h < 2; ++h) {
      float row[3];
      float mx = -1e30f;
      for (int s = 0; s < 3; ++s) {
        float dot = 0;
        for (int d = 0; d < 4; ++d) dot += qv[h * 4 + d] * kv[s * 4 + d];
        row[s] = maskv[s] ? dot : -10000.f;
        mx = std::max(mx, row[s]);
      }
      float sum = 0;
      for (float& r : row) {
        r = std::exp(r - mx);
        sum += r;
      }
      for (float& r : row) r /= sum;
      for (int d = 0; d < 4; ++d) {
        float acc = 0;
        for (int s = 0; s < 3; ++s)
          acc += row[s] * vv[d * 3 + s];  // v is [1,1,4,3]
        want[h * 4 + d] = acc;
      }
    }
    Expect("composite sdpa_transposed", b, g,
           {qv, kv, vv, Wire(kBool, {1, 1, 0}), Wire(kI32, {0, 1})}, want,
           1e-4f, 1e-4f);
  }
  {
    LiteRtSubgraphT g;
    const int d = 4;
    LiteRtTensor x = Input(g, {1, 1, 16}), pos = TypedInput(g, kI32, {1, 1});
    LiteRtTensor qw = Input(g, {d}), kw = Input(g, {d});
    LiteRtTensor qo = fake::AddTensor(g, {1, 2, 1, d}),
                 ko = fake::AddTensor(g, {1, 1, 1, d}),
                 vo = fake::AddTensor(g, {1, 1, 1, d});
    AddComposite(
        g, "odml.qkv_norm_rope",
        FlexAttrs({FInt("num_heads", 2), FInt("num_kv_heads", 1),
                   FInt("head_dim", d), FReal("epsilon", 1e-4f),
                   FReal("min_timescale", 1.f), FReal("max_timescale", 100.f),
                   FReal("proportion", 0.5f), FBool("has_v_norm", false)}),
        {x, pos, qw, kw}, {qo, ko, vo});
    g.outputs = {qo, ko, vo};
    const Floats xv = Random(16, 11, 0.2f, 1.2f), qwv = {1, 1, 1, 1},
                 kwv = {1, 0.5f, 1, 2};
    auto norm = [](Floats h, const Floats& w, float eps) {
      float mean = 0;
      for (float v : h) mean += v * v;
      mean /= static_cast<float>(h.size());
      const float inv = 1.f / std::sqrt(mean + eps);
      for (size_t i = 0; i < h.size(); ++i) h[i] *= inv * w[i];
      return h;
    };
    Floats q0 = norm({xv.begin(), xv.begin() + 4}, qwv, 1e-4f);
    Floats q1 = norm({xv.begin() + 4, xv.begin() + 8}, qwv, 1e-4f);
    Floats kk = norm({xv.begin() + 8, xv.begin() + 12}, kwv, 1e-4f);
    Floats vv(xv.begin() + 12, xv.end());
    const float c0 = std::cos(1.f), s0 = std::sin(1.f), c1 = 1.f, s1 = 0.f;
    auto rotate = [&](Floats h) {
      const float l0 = h[0], l1 = h[1], r0 = h[2], r1 = h[3];
      h[0] = l0 * c0 - r0 * s0;
      h[1] = l1 * c1 - r1 * s1;
      h[2] = r0 * c0 + l0 * s0;
      h[3] = r1 * c1 + l1 * s1;
      return h;
    };
    q0 = rotate(q0);
    q1 = rotate(q1);
    kk = rotate(kk);
    Floats qw_out, kw_out;
    qw_out.insert(qw_out.end(), q0.begin(), q0.end());
    qw_out.insert(qw_out.end(), q1.begin(), q1.end());
    ExpectAll("composite qkv_norm_rope", b, g, {xv, Wire(kI32, {1}), qwv, kwv},
              {qw_out, kk, vv}, 2e-5f, 2e-4f);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor conv = Input(g, {1, 1, 6}), zba = Input(g, {1, 1, 4}),
                 al = Input(g, {1}), dt = Input(g, {1});
    LiteRtTensor nw = Input(g, {2}), st = Input(g, {1, 1, 2, 2});
    LiteRtTensor y = fake::AddTensor(g, {1, 1, 2}),
                 ns = fake::AddTensor(g, {1, 1, 2, 2});
    AddComposite(g, "odml.gated_delta_block",
                 FlexAttrs({FReal("eps", 1e-5f), FReal("norm_eps", 1e-5f),
                            FInt("mode", 0)}),
                 {conv, zba, al, dt, nw, st}, {y, ns});
    g.outputs = {y, ns};
    const Floats cv = {0.2f, -0.3f, 0.4f, 0.1f, 0.5f, -0.2f},
                 zv = {0.3f, -0.4f, 0.5f, -0.6f};
    const Floats av = {0.1f}, dv = {0.2f}, wv = {1.f, 0.5f},
                 sv = {0.1f, -0.2f, 0.3f, 0.4f};
    auto l2 = [](Floats h, float eps, float scale) {
      float mean = 0;
      for (float v : h) mean += v * v;
      const float inv = 1.f / std::sqrt(mean / static_cast<float>(h.size()) +
                                        eps / static_cast<float>(h.size()));
      const float mul = scale / std::sqrt(static_cast<float>(h.size()));
      for (float& v : h) v *= inv * mul;
      return h;
    };
    Floats q = l2({cv[0], cv[1]}, 1e-5f, 1.f / std::sqrt(2.f));
    Floats k = l2({cv[2], cv[3]}, 1e-5f, 1.f);
    const Floats v = {cv[4], cv[5]};
    const float a = zv[3] + dv[0];
    const float soft =
        std::max(a, 0.f) + std::log(1.f + std::exp(-std::fabs(a)));
    const float beta = 1.f / (1.f + std::exp(-zv[2]));
    const float gate = -std::exp(av[0]) * soft;
    Floats core, state;
    RefGatedDelta(q, k, v, {beta}, {gate}, sv, {}, {1, 1, 1, 1, 2, 2}, &core,
                  &state);
    float mean = core[0] * core[0] + core[1] * core[1];
    const float inv = 1.f / std::sqrt(mean / 2.f + 1e-5f);
    const Floats out = {core[0] * inv * wv[0] * silu(zv[0]),
                        core[1] * inv * wv[1] * silu(zv[1])};
    ExpectAll("composite gated_delta_block", b, g, {cv, zv, av, dv, wv, sv},
              {out, state}, 2e-4f, 2e-4f);
  }
}

void CaseCoverage(const Backend& b) {
  CaseComposites(b);
  CaseNms(b, "nms v4", false, 12, 5, 0.3f, 0.2f, 60);
  CaseNms(b, "nms v5 padded", true, 8, 10, 0.5f, 0.3f, 61);
  CaseNms(b, "nms v4 single result", false, 6, 1, 0.5f, 0.f, 62);
  // gated_delta_update, recurrent (decode / short prefill) and chunked
  // (64-token chunks plus a recurrent tail) with grouped key heads and
  // valid_len.
  CaseGatedDelta(b, "gdn recurrent gqa", 0, {1, 4, 2, 5, 3, 2}, {}, false, 1,
                 1e-4f);
  CaseGatedDelta(b, "gdn recurrent valid_len int32", 0, {2, 2, 2, 4, 3, 3},
                 {2, 4}, false, 2, 1e-4f);
  CaseGatedDelta(b, "gdn decode step", 0, {1, 2, 1, 1, 4, 4}, {}, false, 3,
                 1e-4f);
  CaseGatedDelta(b, "gdn chunked plus tail", 1, {1, 2, 1, 70, 4, 3}, {}, false,
                 4, 2e-3f);
  CaseGatedDelta(b, "gdn chunked valid_len float", 1, {1, 2, 2, 64, 3, 2}, {40},
                 true, 5, 2e-3f);
  CaseGatedDelta(b, "gdn chunk only", 1, {1, 1, 1, 64, 2, 2}, {}, false, 6,
                 2e-3f);
  CaseTrilInv(b, "gdn tril inv 6", {2, 6, 6}, 10);
  CaseTrilInv(b, "gdn tril inv 9 rank 5", {1, 2, 3, 9, 9}, 11);
  CaseTrilInv(b, "gdn tril inv 64", {1, 64, 64}, 12);

  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 3, 4}), r = fake::AddTypedTensor(g, kI32, {});
    fake::AddOp(g, kLiteRtOpCodeTflRank, {x}, r);
    g.outputs = {r};
    Expect("rank", b, g, {Random(24, 20)}, {3.f});
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor a = TypedInput(g, kI32, {3}), c = TypedInput(g, kI32, {2}),
                 y = fake::AddTypedTensor(g, kI32, {3});
    fake::AddOp(g, kLiteRtOpCodeTflBroadcastArgs, {a, c}, y);
    g.outputs = {y};
    Expect("broadcast args int32", b, g,
           {Wire(kI32, {2, 1, 4}), Wire(kI32, {3, 1})}, {2, 3, 4});
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor a = TypedConst(g, kI64, {1}, {5}),
                 c = TypedInput(g, kI64, {3}),
                 y = fake::AddTypedTensor(g, kI64, {3});
    fake::AddOp(g, kLiteRtOpCodeTflBroadcastArgs, {a, c}, y);
    g.outputs = {y};
    Expect("broadcast args int64 const", b, g, {Wire(kI64, {2, 1, 1})},
           {2, 1, 5});
  }
  {
    Floats y = Random(6, 21), x = Random(3, 22);
    y[1] = 0.f, x[1] = 0.f;  // atan2(0, 0) = 0 and atan2(y, 0) = +-pi / 2
    CaseZip(
        b, "atan2", kLiteRtOpCodeTflAtan2, kF32, {2, 3}, {3}, false, y, x,
        [](float u, float v) { return std::atan2(u, v); }, kF32);
  }
  auto ints = [](float u, float v, auto f) {
    return static_cast<float>(
        f(static_cast<int32_t>(u), static_cast<int32_t>(v)));
  };
  CaseZip(
      b, "bitwise xor", kLiteRtOpCodeTflBitwiseXor, kI32, {2, 3}, {3}, false,
      {5, -3, 1023, -1024, 0, 7}, {3, -1, 255},
      [&](float u, float v) {
        return ints(u, v, [](int32_t p, int32_t q) { return p ^ q; });
      },
      kI32, 0.f, 0.f);
  CaseZip(
      b, "right shift clamped", kLiteRtOpCodeTflRightShift, kI32, {2, 3}, {3},
      false, {1000, -1000, 7, -7, 123456, -1}, {1, 40, -2},
      [&](float u, float v) {
        return ints(u, v, [](int32_t p, int32_t q) {
          return p >> std::min(std::max(q, 0), 31);
        });
      },
      kI32, 0.f, 0.f);
  CaseZip(
      b, "shlo shift left wraps", kLiteRtOpCodeShloShiftLeft, kI32, {2, 3}, {3},
      false, {1, -3, 5, 3, 1, -1}, {0, 31, 33},
      [&](float u, float v) {
        return ints(u, v, [](int32_t p, int32_t q) {
          return q < 0 || q > 31
                     ? 0
                     : static_cast<int32_t>(static_cast<uint32_t>(p) << q);
        });
      },
      kI32, 0.f, 0.f);
  {
    const Floats f = {1.5f, -2.f, 0.f, 3.25f};
    Floats bits(f.size());
    for (size_t i = 0; i < f.size(); ++i) {
      int32_t v = 0;
      std::memcpy(&v, &f[i], 4);
      bits[i] = static_cast<float>(v);
    }
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {4}), y = fake::AddTypedTensor(g, kI32, {4});
    fake::AddOp(g, kLiteRtOpCodeTflBitcast, {x}, y);
    g.outputs = {y};
    Expect("bitcast f32 to i32", b, g, {f}, bits, 0.f, 0.f);
    LiteRtSubgraphT h;
    LiteRtTensor u = TypedInput(h, kI32, {4}), w = fake::AddTensor(h, {4});
    fake::AddOp(h, kLiteRtOpCodeTflBitcast, {u}, w);
    h.outputs = {w};
    Expect("bitcast i32 to f32", b, h, {Wire(kI32, bits)}, f, 0.f, 0.f);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 3}), y = fake::AddTensor(g, {2, 3, 3});
    fake::AddOp(g, kLiteRtOpCodeTflMatrixDiag, {x}, y);
    g.outputs = {y};
    const Floats xv = Random(6, 23);
    Floats want(18, 0.f);
    for (int m = 0; m < 2; ++m)
      for (int i = 0; i < 3; ++i) want[m * 9 + i * 4] = xv[m * 3 + i];
    Expect("matrix diag", b, g, {xv}, want);
  }
  for (const Ints& d : {Ints{2, 3, 4}, Ints{4, 2}}) {
    LiteRtSubgraphT g;
    Ints dd(d.begin(), d.end() - 2);
    const int rows = d[d.size() - 2], cols = d.back(), m = std::min(rows, cols);
    dd.push_back(m);
    LiteRtTensor x = Input(g, d), diag = Input(g, dd),
                 y = fake::AddTensor(g, d);
    fake::AddOp(g, kLiteRtOpCodeTflMatrixSetDiag, {x, diag}, y);
    g.outputs = {y};
    const Floats xv = Random(Count(d), 24), dv = Random(Count(dd), 25);
    Floats want = xv;
    for (size_t mat = 0; mat < Count(d) / (rows * cols); ++mat)
      for (int i = 0; i < m; ++i)
        want[mat * rows * cols + i * cols + i] = dv[mat * m + i];
    Expect(d.size() == 3 ? "matrix set diag wide" : "matrix set diag tall", b,
           g, {xv, dv}, want);
  }
  CaseLrn(b, "lrn radius 2", {1, 2, 2, 7}, 2, 1.f, 0.5f, 0.75f, 26);
  CaseLrn(b, "lrn radius 0", {2, 1, 3, 4}, 0, 2.f, 1.f, 0.5f, 27);
  CaseLrn(b, "lrn radius beyond channels", {1, 1, 2, 3}, 10, 1.f, 0.25f, 1.f,
          28);
  CaseDilate(b, "dilate runtime value", kF32, {2, 3}, {2, 3}, 7.5f, false, 29);
  CaseDilate(b, "dilate int32 one axis", kI32, {3, 2}, {1, 2}, -9.f, true, 30);
  Window3 same, valid2, dil;
  valid2.same = false, valid2.s[0] = 2, valid2.s[1] = 2;
  dil.d[0] = 2, dil.d[2] = 2;
  CaseConv3d(b, "conv3d same", false, {1, 4, 5, 5, 2}, {3, 3, 3, 2, 4}, false,
             same, 0, 31);
  CaseConv3d(b, "conv3d valid stride 2 bias relu", false, {1, 5, 6, 5, 3},
             {2, 3, 2, 3, 2}, true, valid2, 1, 32);
  CaseConv3d(b, "conv3d dilation", false, {1, 5, 5, 5, 2}, {2, 2, 2, 2, 3},
             false, dil, 0, 33);
  Window3 same2;
  same2.s[0] = same2.s[1] = same2.s[2] = 2;
  Window3 valid1;
  valid1.same = false;
  CaseConv3d(b, "conv3d transpose same stride 2", true, {1, 6, 6, 6, 3},
             {3, 3, 3, 3, 2}, false, same2, 0, 34);
  CaseConv3d(b, "conv3d transpose valid bias", true, {1, 5, 4, 4, 2},
             {2, 2, 2, 2, 3}, true, valid1, 3, 35);
  CaseConv3d(b, "conv3d transpose odd output", true, {1, 5, 5, 5, 2},
             {2, 2, 2, 2, 2}, false, same2, 0, 36);
  CaseSparseToDense(b, "sparse to dense 2d", kI32, {3, 4},
                    {{0, 1}, {2, 3}, {1, 0}}, false, 0.5f);
  CaseSparseToDense(b, "sparse to dense 1d scalar value", kI32, {6},
                    {{4}, {1}, {5}}, true, -1.f);
  CaseSparseToDense(b, "sparse to dense int64 indices", kI64, {2, 2, 3},
                    {{1, 1, 2}, {0, 0, 0}}, false, 0.f);
  {
    LiteRtSubgraphT g;
    LiteRtTensor c = TypedConst(g, kBool, {2, 3}, {1, 0, 1, 0, 0, 1}),
                 w = fake::AddTypedTensor(g, kI64, {3, 2});
    LiteRtTensor wf = fake::AddTensor(g, {3, 2}), x = Input(g, {3, 2}),
                 y = fake::AddTensor(g, {3, 2});
    fake::AddOp(g, kLiteRtOpCodeTflWhere, {c}, w);
    fake::AddOp(g, kLiteRtOpCodeTflCast, {w}, wf);
    fake::AddOp(g, kLiteRtOpCodeTflAdd, {wf, x}, y);
    g.outputs = {y};
    const Floats xv = Random(6, 37);
    const Floats coords = {0, 0, 0, 2, 1, 2};
    Floats want(6);
    for (size_t i = 0; i < 6; ++i) want[i] = coords[i] + xv[i];
    Expect("where constant", b, g, {xv}, want);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor c = TypedConst(g, kF32, {6}, {3, 1, 3, 2, 1, 5}),
                 u = fake::AddTensor(g, {4});
    LiteRtTensor idx = fake::AddTypedTensor(g, kI32, {6}), x = Input(g, {4}),
                 y = fake::AddTensor(g, {4});
    fake::AddMultiOutputOp(g, kLiteRtOpCodeTflUnique, {c}, {u, idx});
    fake::AddOp(g, kLiteRtOpCodeTflAdd, {u, x}, y);
    g.outputs = {idx, y};  // the partition lists results in op order
    const Floats xv = Random(4, 38);
    ExpectAll(
        "unique constant", b, g, {xv},
        {{0, 1, 0, 2, 1, 3}, {3 + xv[0], 1 + xv[1], 2 + xv[2], 5 + xv[3]}});
  }

  // StableHLO.
  const Ints d = {2, 3};
  const Floats xs = Random(6, 40), pos = Random(6, 41, 0.5f, 3.f);
  CaseMap(b, "shlo logistic", kLiteRtOpCodeShloLogistic, kF32, d, xs,
          [](float v) { return 1.f / (1.f + std::exp(-v)); });
  CaseMap(b, "shlo cosine", kLiteRtOpCodeShloCosine, kF32, d, xs,
          [](float v) { return std::cos(v); });
  CaseMap(b, "shlo exponential", kLiteRtOpCodeShloExponential, kF32, d, xs,
          [](float v) { return std::exp(v); });
  CaseMap(b, "shlo floor", kLiteRtOpCodeShloFloor, kF32, d,
          Random(6, 42, -3.f, 3.f), [](float v) { return std::floor(v); });
  CaseMap(b, "shlo log", kLiteRtOpCodeShloLog, kF32, d, pos,
          [](float v) { return std::log(v); });
  CaseMap(b, "shlo rsqrt", kLiteRtOpCodeShloRsqrt, kF32, d, pos,
          [](float v) { return 1.f / std::sqrt(v); });
  CaseMap(b, "shlo tanh", kLiteRtOpCodeShloTanh, kF32, d, xs,
          [](float v) { return std::tanh(v); });
  CaseMap(b, "shlo abs int32", kLiteRtOpCodeShloAbs, kI32, d,
          {-3, 2, 0, -7, 5, -1}, [](float v) { return std::fabs(v); });
  CaseMap(b, "shlo negate", kLiteRtOpCodeShloNegate, kF32, d, xs,
          [](float v) { return -v; });
  CaseMap(b, "shlo cbrt", kLiteRtOpCodeShloCbrt, kF32, d,
          Random(6, 43, -8.f, 8.f), [](float v) { return std::cbrt(v); });
  const Floats ys = Random(3, 44), ypos = Random(3, 45, 0.5f, 2.f);
  CaseZip(b, "shlo add", kLiteRtOpCodeShloAdd, kF32, d, {3}, false, xs, ys,
          std::plus<float>(), kF32);
  CaseZip(b, "shlo subtract int32", kLiteRtOpCodeShloSubtract, kI32, d, {3},
          true, {1, 2, 3, 4, 5, 6}, {7, -1, 2}, std::minus<float>(), kI32);
  CaseZip(b, "shlo multiply", kLiteRtOpCodeShloMultiply, kF32, d, d, false, xs,
          Random(6, 46), std::multiplies<float>(), kF32);
  CaseZip(b, "shlo divide", kLiteRtOpCodeShloDivide, kF32, d, {3}, false, xs,
          ypos, std::divides<float>(), kF32);
  CaseZip(
      b, "shlo maximum", kLiteRtOpCodeShloMaximum, kF32, d, {3}, false, xs, ys,
      [](float u, float v) { return std::fmax(u, v); }, kF32);
  CaseZip(
      b, "shlo minimum", kLiteRtOpCodeShloMinimum, kF32, d, {3}, false, xs, ys,
      [](float u, float v) { return std::fmin(u, v); }, kF32);
  CaseZip(
      b, "shlo power", kLiteRtOpCodeShloPower, kF32, d, {3}, false, pos, ys,
      [](float u, float v) { return std::pow(u, v); }, kF32);
  CaseZip(
      b, "shlo remainder", kLiteRtOpCodeShloRemainder, kF32, d, {3}, false,
      Random(6, 47, -5.f, 5.f), ypos,
      [](float u, float v) { return std::fmod(u, v); }, kF32);
  CaseZip(
      b, "shlo remainder int32", kLiteRtOpCodeShloRemainder, kI32, d, {3},
      false, {7, -7, 9, -9, 4, 0}, {3, 3, -4},
      [&](float u, float v) {
        return ints(u, v, [](int32_t p, int32_t q) { return p % q; });
      },
      kI32, 0.f, 0.f);
  CaseZip(
      b, "shlo and bool", kLiteRtOpCodeShloAnd, kBool, d, {3}, false,
      {1, 0, 1, 1, 0, 0}, {1, 1, 0},
      [](float u, float v) { return static_cast<float>(u != 0.f && v != 0.f); },
      kBool);
  CaseZip(
      b, "shlo or bool", kLiteRtOpCodeShloOr, kBool, d, {3}, false,
      {1, 0, 1, 1, 0, 0}, {0, 1, 0},
      [](float u, float v) { return static_cast<float>(u != 0.f || v != 0.f); },
      kBool);
  CaseZip(
      b, "shlo and int32", kLiteRtOpCodeShloAnd, kI32, d, {3}, false,
      {12, -1, 7, -8, 255, 0}, {10, 6, -3},
      [&](float u, float v) {
        return ints(u, v, [](int32_t p, int32_t q) { return p & q; });
      },
      kI32, 0.f, 0.f);
  CaseZip(
      b, "shlo or int32", kLiteRtOpCodeShloOr, kI32, d, {3}, false,
      {12, -1, 7, -8, 255, 0}, {10, 6, -3},
      [&](float u, float v) {
        return ints(u, v, [](int32_t p, int32_t q) { return p | q; });
      },
      kI32, 0.f, 0.f);
  {
    LiteRtSubgraphT g;
    LiteRtTensor lo = TypedConst(g, kF32, {}, {-0.2f}), x = Input(g, d),
                 hi = Input(g, d), y = fake::AddTensor(g, d);
    fake::AddOp(g, kLiteRtOpCodeShloClamp, {lo, x, hi}, y);
    g.outputs = {y};
    const Floats hv = Random(6, 48, 0.f, 0.5f);
    Floats want(6);
    for (size_t i = 0; i < 6; ++i)
      want[i] = std::fmin(std::fmax(xs[i], -0.2f), hv[i]);
    Expect("shlo clamp", b, g, {xs, hv}, want);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor c = TypedInput(g, kBool, d), x = Input(g, d), z = Input(g, d),
                 y = fake::AddTensor(g, d);
    fake::AddOp(g, kLiteRtOpCodeShloSelect, {c, x, z}, y);
    g.outputs = {y};
    const Floats cv = {1, 0, 0, 1, 1, 0}, zv = Random(6, 49);
    Floats want(6);
    for (size_t i = 0; i < 6; ++i) want[i] = cv[i] != 0.f ? xs[i] : zv[i];
    Expect("shlo select", b, g, {Wire(kBool, cv), xs, zv}, want);
  }
  for (const LiteRtElementType to : {kI32, kF32}) {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, d), y = fake::AddTypedTensor(g, to, d);
    fake::AddOp(g, kLiteRtOpCodeShloConvert, {x}, y);
    g.outputs = {y};
    const Floats xv = Random(6, 50, -5.f, 5.f);
    Floats want(6);
    for (size_t i = 0; i < 6; ++i)
      want[i] = to == kI32 ? std::trunc(xv[i]) : xv[i];
    Expect(to == kI32 ? "shlo convert to int32" : "shlo convert to same type",
           b, g, {xv}, want);
  }
  CaseReshape(b, "shlo reshape", {2, 3}, {3, 2}, 51, kLiteRtOpCodeShloReshape);
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, d), z = Input(g, {2, 1}),
                 y = fake::AddTensor(g, {2, 4});
    fake::AddOp(g, kLiteRtOpCodeShloConcatenate, {x, z}, y);
    g.outputs = {y};
    const Floats zv = {9, 8};
    Expect("shlo concatenate", b, g, {xs, zv},
           {xs[0], xs[1], xs[2], 9, xs[3], xs[4], xs[5], 8});
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor i = fake::AddTensor(g, {5}), x = Input(g, {5}),
                 y = fake::AddTensor(g, {5});
    fake::AddOp(g, kLiteRtOpCodeShloIota, {}, i);
    fake::AddOp(g, kLiteRtOpCodeShloAdd, {i, x}, y);
    g.outputs = {y};
    const Floats xv = Random(5, 52);
    Expect("shlo iota", b, g, {xv},
           {xv[0], 1 + xv[1], 2 + xv[2], 3 + xv[3], 4 + xv[4]});
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {4, 5}), s0 = TypedInput(g, kI32, {}),
                 s1 = TypedInput(g, kI32, {});
    LiteRtTensor y = fake::AddTensor(g, {2, 3});
    fake::AddOp(g, kLiteRtOpCodeShloDynamicSlice, {x, s0, s1}, y);
    g.outputs = {y};
    const Floats xv = Random(20, 53);
    Floats want;
    for (int i = 1; i < 3; ++i)
      for (int j = 2; j < 5; ++j)
        want.push_back(xv[i * 5 + j]);  // start 3 clamps to 2
    Expect("shlo dynamic slice", b, g, {xv, Wire(kI32, {1}), Wire(kI32, {3})},
           want);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {4, 5}), u = Input(g, {4, 2}),
                 s0 = TypedInput(g, kI32, {}), s1 = TypedInput(g, kI32, {});
    LiteRtTensor y = fake::AddTensor(g, {4, 5});
    fake::AddOp(g, kLiteRtOpCodeShloDynamicUpdateSlice, {x, u, s0, s1}, y);
    g.outputs = {y};
    const Floats xv = Random(20, 54), uv = Random(8, 55);
    Floats want = xv;
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 2; ++j)
        want[i * 5 + 3 + j] = uv[i * 2 + j];  // start 4 clamps to 3
    Expect("shlo dynamic update slice", b, g,
           {xv, uv, Wire(kI32, {0}), Wire(kI32, {4})}, want);
  }
}

// Ops the plugin leaves to the CPU: their options or attributes are not
// reachable through the compiler context, or their results depend on runtime
// data.
void CaseCoverageRejections(const Backend& b) {
  auto selected = [&](LiteRtSubgraphT& g) {
    LiteRtOpListT list;
    REQUIRE_OK(b.plugin_api->compiler_plugin_partition(b.plugin, b.soc.c_str(),
                                                       &g, &list));
    return list.ops.size();
  };
  auto custom = [&](const std::string& code, const Bytes& options, int n) {
    LiteRtSubgraphT g;
    const Ints qd = {1, 1, n, 2}, gd = {1, 1, n}, sd = {1, 1, 2, 2};
    std::vector<LiteRtTensor> ins = {Input(g, qd), Input(g, qd), Input(g, qd),
                                     Input(g, gd), Input(g, gd), Input(g, sd)};
    fake::OpOptions o;
    o.custom_code = code;
    o.custom_options = options;
    fake::AddMultiOutputOp(g, kLiteRtOpCodeTflCustom, ins,
                           {fake::AddTensor(g, qd), fake::AddTensor(g, sd)}, o);
    return selected(g);
  };
  CHECK(custom("gated_delta_update", GdnOptions(0, "float32"), 3) ==
        1);  // the control
  CHECK(custom("some_other_op", {}, 3) == 0);
  CHECK(custom("", {}, 3) == 0);  // no custom code
  CHECK(custom("gated_delta_update", GdnOptions(2, "float32"), 3) ==
        0);  // unknown mode
  CHECK(custom("gated_delta_update", GdnOptions(0, "bfloat16"), 3) ==
        0);  // reduced-precision state
  CHECK(custom("gated_delta_update", GdnOptions(0, "float32"), 300) ==
        0);  // too long to unroll
  CHECK(custom("gated_delta_update", GdnOptions(1, "float32"), 300) ==
        1);  // chunked instead
  auto one = [&](LiteRtOpCode code, const std::vector<LiteRtTensor>& ins,
                 LiteRtTensor out, LiteRtSubgraphT& g,
                 const fake::OpOptions& o = {}) {
    fake::AddOp(g, code, ins, out, o);
    return selected(g);
  };
  {
    LiteRtSubgraphT g;
    fake::OpOptions o;
    o.custom_code = "gdn_tril_inv";
    CHECK(one(kLiteRtOpCodeTflCustom, {Input(g, {2, 3, 4})},
              fake::AddTensor(g, {2, 3, 4}), g, o) == 0);  // not square
  }
  {
    LiteRtSubgraphT g;
    fake::OpOptions o;
    o.radius = 1;
    CHECK(one(kLiteRtOpCodeTflLocalResponseNormalization, {Input(g, {2, 3, 4})},
              fake::AddTensor(g, {2, 3, 4}), g, o) == 0);
  }
  {
    LiteRtSubgraphT
        g;  // filter input channels differ from the input's (grouped)
    LiteRtTensor w = fake::AddConstant(g, {1, 1, 1, 1, 2}, Random(2, 1));
    CHECK(one(kLiteRtOpCodeTflConv3d, {Input(g, {1, 2, 2, 2, 2}), w},
              fake::AddTensor(g, {1, 2, 2, 2, 2}), g) == 0);
  }
  {
    LiteRtSubgraphT g;  // runtime dilations
    LiteRtTensor k = TypedInput(g, kI32, {2}), v = TypedConst(g, kF32, {}, {0});
    CHECK(one(kLiteRtOpCodeTflDilate, {Input(g, {2, 2}), k, v},
              fake::AddTensor(g, {3, 3}), g) == 0);
  }
  {
    LiteRtSubgraphT g;  // runtime output shape
    LiteRtTensor i = TypedInput(g, kI32, {2}), s = TypedInput(g, kI32, {1}),
                 v = TypedConst(g, kF32, {}, {1}),
                 z = TypedConst(g, kF32, {}, {0});
    CHECK(one(kLiteRtOpCodeTflSparseToDense, {i, s, v, z},
              fake::AddTensor(g, {4}), g) == 0);
  }
  {
    LiteRtSubgraphT g;  // the number of true elements is data-dependent
    CHECK(one(kLiteRtOpCodeTflWhere, {TypedInput(g, kBool, {4})},
              fake::AddTypedTensor(g, kI64, {2, 1}), g) == 0);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {4});
    fake::AddMultiOutputOp(
        g, kLiteRtOpCodeTflUnique, {x},
        {fake::AddTensor(g, {2}), fake::AddTypedTensor(g, kI32, {4})});
    CHECK(selected(g) == 0);
  }
  {
    LiteRtSubgraphT g;  // sizes differ
    CHECK(one(kLiteRtOpCodeTflBitcast, {Input(g, {2})},
              fake::AddTypedTensor(g, kI64, {2}), g) == 0);
  }
  for (const bool runtime_max :
       {false, true}) {  // soft NMS, or a runtime max_output_size
    LiteRtSubgraphT g;
    LiteRtTensor mo = runtime_max ? TypedInput(g, kI32, {})
                                  : fake::AddInt32Constant(g, {}, {3});
    std::vector<LiteRtTensor> ins = {
        Input(g, {4, 4}),
        Input(g, {4}),
        mo,
        TypedConst(g, kF32, {}, {0.5f}),
        TypedConst(g, kF32, {}, {0.f}),
        TypedConst(g, kF32, {}, {runtime_max ? 0.f : 0.5f})};
    fake::AddMultiOutputOp(
        g, kLiteRtOpCodeTflNonMaxSuppressionV5, ins,
        {fake::AddTypedTensor(g, kI32, {3}), fake::AddTensor(g, {3}),
         fake::AddTypedTensor(g, kI32, {})});
    CHECK(selected(g) == 0);
  }
  {
    LiteRtSubgraphT
        g;  // the iota dimension of a rank-2 result is not reachable
    LiteRtTensor i = fake::AddTensor(g, {2, 3});
    fake::AddOp(g, kLiteRtOpCodeShloIota, {}, i);
    CHECK(selected(g) == 0);
  }
  {
    LiteRtSubgraphT g;  // two partial axes
    LiteRtTensor s0 = TypedInput(g, kI32, {}), s1 = TypedInput(g, kI32, {});
    CHECK(one(kLiteRtOpCodeShloDynamicUpdateSlice,
              {Input(g, {4, 5}), Input(g, {2, 2}), s0, s1},
              fake::AddTensor(g, {4, 5}), g) == 0);
  }
  {
    LiteRtSubgraphT
        g;  // an unknown composite stays unselected, so LiteRT can inline it
    fake::OpOptions o;
    o.composite_name = "odml.not_a_real_op";
    fake::AddOp(g, kLiteRtOpCodeShloComposite, {Input(g, {2, 3})},
                fake::AddTensor(g, {2, 3}), o);
    CHECK(selected(g) == 0);
  }
  {
    LiteRtSubgraphT g;  // a ring-buffer cache and a gated short conv are not
                        // the formulas lowered here
    fake::OpOptions o;
    o.composite_name = "odml.cache_update";
    o.composite_attributes = FlexAttrs({FBool("is_ring_buffer", true)});
    std::vector<LiteRtTensor> ins = {
        Input(g, {1, 1, 1, 2}),   Input(g, {1, 1, 1, 2}),
        TypedInput(g, kI32, {4}), Input(g, {1, 1, 4, 2}),
        Input(g, {1, 1, 2, 4}),   TypedInput(g, kI32, {4}),
        TypedInput(g, kI32, {4})};
    fake::AddMultiOutputOp(
        g, kLiteRtOpCodeShloComposite, ins,
        {fake::AddTensor(g, {1, 1, 4, 2}), fake::AddTensor(g, {1, 1, 2, 4})},
        o);
    CHECK(selected(g) == 0);
  }
  // Options, attributes or subgraphs the compiler context does not expose;
  // stateful, random or complex ops. A composite with no name (and any name
  // this plugin does not implement) stays unselected, so LiteRT inlines its
  // decomposition.
  for (LiteRtOpCode code : {kLiteRtOpCodeTflLstm,
                            kLiteRtOpCodeTflUnidirectionalSequenceLstm,
                            kLiteRtOpCodeTflRnn,
                            kLiteRtOpCodeTflSvdf,
                            kLiteRtOpCodeTflReverseSequence,
                            kLiteRtOpCodeTflBucketize,
                            kLiteRtOpCodeTflWhile,
                            kLiteRtOpCodeTflIf,
                            kLiteRtOpCodeTflCallOnce,
                            kLiteRtOpCodeTflRandomUniform,
                            kLiteRtOpCodeTflMultinomial,
                            kLiteRtOpCodeTflRfft2d,
                            kLiteRtOpCodeTflVarHandle,
                            kLiteRtOpCodeShloComposite,
                            kLiteRtOpCodeShloCompare,
                            kLiteRtOpCodeShloSlice,
                            kLiteRtOpCodeShloTranspose,
                            kLiteRtOpCodeShloBroadcastInDim,
                            kLiteRtOpCodeShloReduce,
                            kLiteRtOpCodeShloGather,
                            kLiteRtOpCodeShloConvolution}) {
    LiteRtSubgraphT g;
    CHECK(one(code, {Input(g, {2, 3})}, fake::AddTensor(g, {2, 3}), g) == 0);
  }
}

int main(int argc, char** argv) {
  const Config cfg = ParseArgs(argc, argv);
  unsetenv("MIGRAPHX_MOCK_GPU");
  const auto* p = QueryPlugin(OpenLib(cfg.plugin_lib));
  LiteRtCompilerPlugin plugin = nullptr;
  REQUIRE_OK(p->create_compiler_plugin(fake::CompilerContext(), &plugin,
                                       nullptr, nullptr));
  const auto* d = QueryDispatch(OpenLib(cfg.dispatch_lib));
  REQUIRE_OK(d->initialize(fake::RuntimeContext(), nullptr, nullptr));
  const Backend b{p, plugin, d, cfg.soc_model};

  // Broadcasting and fused activations.
  CaseBinary(b, "add row broadcast", kLiteRtOpCodeTflAdd, {2, 3, 4}, {4}, true,
             0, 1);
  CaseBinary(b, "mul double broadcast", kLiteRtOpCodeTflMul, {2, 3, 1}, {1, 4},
             false, 0, 2);
  CaseBinary(b, "sub scalar constant", kLiteRtOpCodeTflSub, {2, 3}, {}, true, 0,
             3);
  CaseBinary(b, "div same shape", kLiteRtOpCodeTflDiv, {2, 3}, {2, 3}, false, 0,
             4);
  for (uint32_t act = 1; act <= 4; ++act) {
    CaseBinary(b, "add fused activation", kLiteRtOpCodeTflAdd, {3, 5}, {3, 5},
               false, act, 10 + act);
  }
  CaseBinary(b, "mul fused relu6", kLiteRtOpCodeTflMul, {2, 3}, {3}, true, 3,
             20);
  CaseUnary(b, "relu6", kLiteRtOpCodeTflRelu6, 30);
  CaseUnary(b, "relu n1 to 1", kLiteRtOpCodeTflReluN1To1, 31);
  CaseUnary(b, "logistic", kLiteRtOpCodeTflLogistic, 32);
  CaseUnary(b, "tanh", kLiteRtOpCodeTflTanh, 33);
  CaseUnary(b, "exp", kLiteRtOpCodeTflExp, 34, -3.f, 3.f);
  CaseUnary(b, "log", kLiteRtOpCodeTflLog, 35, 0.5f, 8.f);
  CaseUnary(b, "sqrt", kLiteRtOpCodeTflSqrt, 36, 0.5f, 8.f);
  CaseUnary(b, "rsqrt", kLiteRtOpCodeTflRsqrt, 37, 0.5f, 8.f);
  CaseUnary(b, "neg", kLiteRtOpCodeTflNeg, 38);
  CaseUnary(b, "abs", kLiteRtOpCodeTflAbs, 39);
  CaseBinary(b, "maximum row broadcast", kLiteRtOpCodeTflMaximum, {2, 3, 4},
             {4}, true, 0, 22);
  CaseBinary(b, "minimum two inputs", kLiteRtOpCodeTflMinimum, {3, 5}, {3, 5},
             false, 0, 23);
  CaseBinary(b, "maximum scalar constant", kLiteRtOpCodeTflMaximum, {2, 3}, {},
             true, 0, 24);

  CaseFullyConnected(b, "fully connected bias", {3, 5}, 4, true, false, 0, 40);
  CaseFullyConnected(b, "fully connected relu no bias", {3, 5}, 4, false, false,
                     1, 41);
  CaseFullyConnected(b, "fully connected flatten", {2, 3, 5}, 4, true, false, 0,
                     42);
  CaseFullyConnected(b, "fully connected keep dims", {2, 3, 5}, 4, true, true,
                     3, 43);

  const Window same{true, 1, 1, 1, 1}, same2{true, 2, 2, 1, 1},
      valid2{false, 2, 2, 1, 1}, dil2{true, 1, 1, 2, 2},
      mixed{true, 2, 1, 1, 1};
  CaseConv(b, "conv same", {1, 5, 5, 3}, {4, 3, 3, 3}, false, same, 0, 50);
  CaseConv(b, "conv valid stride 2", {2, 7, 7, 3}, {4, 3, 3, 3}, true, valid2,
           0, 51);
  CaseConv(b, "conv same stride 2 asymmetric", {1, 6, 6, 2}, {3, 3, 3, 2}, true,
           same2, 3, 52);
  CaseConv(b, "conv dilation 2", {1, 7, 7, 2}, {3, 3, 3, 2}, false, dil2, 0,
           53);
  CaseConv(b, "conv 1x1", {1, 4, 4, 5}, {6, 1, 1, 5}, true, same, 1, 54);
  CaseConv(b, "conv mixed strides", {1, 7, 8, 2}, {3, 3, 2, 2}, true, mixed, 0,
           55);
  CaseConv(b, "grouped conv", {1, 5, 5, 4}, {4, 3, 3, 2}, true, same, 0, 56);
  CaseConv(b, "depthwise same", {1, 5, 5, 2}, {1, 3, 3, 4}, false, same, 0, 60,
           2);
  CaseConv(b, "depthwise valid stride 2", {2, 7, 7, 3}, {1, 3, 3, 3}, true,
           valid2, 1, 61, 1);
  CaseConv(b, "depthwise relu6", {1, 6, 6, 4}, {1, 3, 3, 4}, true, same2, 3, 62,
           1);

  CasePool(b, "average pool same", {1, 5, 5, 3}, 3, 3, same2, true, 0, 70);
  CasePool(b, "average pool valid", {2, 6, 6, 2}, 2, 2, valid2, true, 0, 71);
  CasePool(b, "max pool same", {1, 5, 5, 3}, 3, 3, same, false, 0, 72);
  CasePool(b, "max pool valid relu", {2, 6, 6, 2}, 2, 2, valid2, false, 1, 73);

  CaseSoftmax(b, "softmax 2d", {3, 6}, 80);
  CaseSoftmax(b, "softmax 3d", {2, 2, 5}, 81);
  CaseReshape(b, "reshape to 2d", {2, 3, 4}, {6, 4}, 90);
  CaseReshape(b, "reshape to 3d", {2, 12}, {2, 3, 4}, 91);
  CaseReshape(b, "squeeze", {2, 1, 3, 1}, {2, 3}, 92, kLiteRtOpCodeTflSqueeze);
  CaseReshape(b, "expand dims", {2, 3}, {2, 1, 3}, 93,
              kLiteRtOpCodeTflExpandDims);
  CaseTranspose(b, "transpose 2d", {3, 4}, {1, 0}, 94);
  CaseTranspose(b, "transpose 4d", {2, 3, 4, 5}, {0, 2, 3, 1}, 95);
  CasePad(b, "pad nhwc spatial", {1, 3, 4, 2}, {0, 0, 1, 1, 2, 0, 0, 0}, 96);
  CasePad(b, "pad rank 2", {2, 3}, {1, 2, 0, 3}, 97);
  CaseBatchMatmul(b, "batch matmul", {3, 4, 5}, {3, 5, 6}, false, false, false,
                  98);
  CaseBatchMatmul(b, "batch matmul adj y const", {2, 4, 5}, {2, 6, 5}, false,
                  true, true, 99);
  CaseBatchMatmul(b, "batch matmul adj x", {2, 5, 4}, {2, 5, 3}, true, false,
                  false, 103);
  CaseBatchMatmul(b, "matmul 2d", {4, 5}, {5, 3}, false, false, true, 104);
  CaseSlice(b, "slice last axis head", {1, 1, 2, 576}, {0, 0, 0, 0},
            {1, 1, 2, 448}, 130);
  CaseSlice(b, "slice last axis tail", {1, 1, 2, 576}, {0, 0, 0, 448},
            {1, 1, 2, 64}, 131);
  CaseSlice(b, "slice two axes", {4, 6}, {1, 2}, {2, 3}, 132);
  CaseSlice(b, "slice size -1", {4, 5}, {1, 0}, {-1, -1}, 133);
  CaseBroadcastTo(b, "broadcast to gqa heads", {1, 2, 1, 3, 4}, {1, 2, 7, 3, 4},
                  134);
  CaseBroadcastTo(b, "broadcast to lower rank input", {4}, {2, 3, 4}, 135);
  CaseBroadcastTo(b, "broadcast to column", {3, 1}, {3, 5}, 136);
  CaseDynamicUpdateSlice(b, "dus decode step", {1, 10, 2, 4}, {1, 1, 2, 4},
                         {0, 3, 0, 0}, true, 140);
  CaseDynamicUpdateSlice(b, "dus prefill chunk", {1, 10, 2, 4}, {1, 4, 2, 4},
                         {0, 5, 0, 0}, true, 141);
  CaseDynamicUpdateSlice(b, "dus constant start", {1, 10, 2, 4}, {1, 3, 2, 4},
                         {0, 2, 0, 0}, false, 142);
  CaseDynamicUpdateSlice(b, "dus start clamped high", {1, 10, 2, 4},
                         {1, 4, 2, 4}, {0, 100, 0, 0}, true, 143);
  CaseDynamicUpdateSlice(b, "dus start clamped low", {1, 10, 2, 4},
                         {1, 2, 2, 4}, {0, -5, 0, 0}, true, 144);
  CaseDynamicUpdateSlice(b, "dus last axis", {2, 3, 5}, {2, 3, 2}, {0, 0, 2},
                         true, 145);
  CaseDynamicUpdateSlice(b, "dus whole operand", {2, 3}, {2, 3}, {0, 0}, true,
                         146);
  CaseDynamicUpdateSlice(b, "dus 2d", {6, 3}, {2, 3}, {4, 0}, false, 147);
  CaseConcat(b, "concat axis 1", {{2, 3}, {2, 2}, {2, 4}}, 1, 0, 100);
  CaseConcat(b, "concat last axis relu", {{2, 2, 3}, {2, 2, 2}}, -1, 1, 101);
  CaseConcat(b, "concat axis 0", {{1, 4}, {2, 4}}, 0, 0, 102);
  CaseMean(b, "global average pool", {2, 3, 4, 5}, {1, 2}, true, 110);
  CaseMean(b, "mean drop dims", {2, 3, 4, 5}, {1, 2}, false, 111);
  CaseMean(b, "mean last axis", {2, 3, 4}, {-1}, false, 112);
  CaseMean(b, "sum keep dims", {2, 3, 4}, {0, 2}, true, 113, true);
  CaseMean(b, "sum drop dims", {2, 3, 4, 5}, {1}, false, 114, true);
  CaseMean(b, "sum to a scalar", {6}, {0}, false, 115, true);
  CaseTinyNetwork(b, 120);
  if (!cfg.using_mock) CaseHalf(b);    // the mock evaluates fp32 only
  if (!cfg.using_mock) CaseTyped(b);   // int32, int64 and bool, likewise
  if (!cfg.using_mock) CasePorted(b);  // operators the mock does not implement
  CaseRejections(b);
  CaseTypedRejections(b);
  CaseByteSizes();
  CaseDtypes(b);
  CaseQuantOps(b);
  CaseHybrid(b);
  CaseQuantized(b);
  CaseQuantRejections(b);
  CasePortedRejections(b);
  CaseCoverage(b);
  CaseCoverageRejections(b);

  p->destroy_compiler_plugin(plugin);
  if (cfg.using_mock) CHECK(MockLiveHandles(cfg) == 0);
  return Finish("stage4_ops");
}
