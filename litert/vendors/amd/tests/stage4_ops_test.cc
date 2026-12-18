// Stage 4 - operator coverage.
//
// Each case builds a small LiteRT graph, partitions and compiles it with the compiler plugin, runs
// the bytecode through Dispatch and compares with an independent CPU implementation of the TFLite
// semantics. Runs on the bundled mock MIGraphX or, with --migraphx_lib=<path>|system, on a real
// MIGraphX (the "ref" target needs no GPU).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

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

bool Close(const Floats& got, const Floats& want, float abs_tol, float rel_tol) {
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!(std::fabs(got[i] - want[i]) <= abs_tol + rel_tol * std::fabs(want[i]))) return false;
  }
  return true;
}

// Partitions, compiles and runs `g`. Every op must be selected, so each case also proves that the
// partitioner and the lowering agree.
bool RunAmd(const Backend& b, LiteRtSubgraphT& g, const std::vector<Floats>& inputs,
            std::vector<Floats>* outputs) {
  LiteRtOpListT list;
  REQUIRE_OK(b.plugin_api->compiler_plugin_partition(b.plugin, b.soc.c_str(), &g, &list));
  if (list.ops.size() != g.ops.size()) {
    std::fprintf(stderr, "  partitioner selected %zu of %zu ops\n", list.ops.size(), g.ops.size());
    return false;
  }
  auto parts = fake::ExtractPartitions(g, list.ops);
  if (parts->subgraphs.size() != 1) return false;
  LiteRtCompiledResult result = nullptr;
  if (LiteRtStatus s = b.plugin_api->compiler_plugin_compile(b.plugin, b.soc.c_str(), parts.get(),
                                                             &result);
      s != kLiteRtStatusOk) {
    std::fprintf(stderr, "  compile failed with status %d\n", static_cast<int>(s));
    return false;
  }
  const void* code = nullptr;
  size_t size = 0;
  REQUIRE_OK(b.plugin_api->get_compiled_result_byte_code(result, 0, &code, &size));
  const std::string bytecode(static_cast<const char*>(code), size);
  const LiteRtMemBuffer mem{-1, bytecode.data(), 0, bytecode.size(), 0};
  std::vector<LiteRtRankedTensorType> in_types, out_types;
  for (LiteRtTensor t : parts->subgraphs[0]->inputs) in_types.push_back(t->type);
  for (LiteRtTensor t : parts->subgraphs[0]->outputs) out_types.push_back(t->type);
  const LiteRtStatus s = RunDispatch(b.dispatch, kLiteRtDispatchExecutableTypeMlModel, mem, in_types,
                                     out_types, inputs, outputs);
  b.plugin_api->destroy_compiled_result(result);
  if (s != kLiteRtStatusOk) std::fprintf(stderr, "  dispatch failed with status %d\n", static_cast<int>(s));
  return s == kLiteRtStatusOk;
}

void Expect(const char* name, const Backend& b, LiteRtSubgraphT& g, const std::vector<Floats>& in,
            const Floats& want, float abs_tol = 1e-5f, float rel_tol = 2e-4f) {
  std::vector<Floats> out;
  const bool ok = RunAmd(b, g, in, &out) && out.size() == 1 && Close(out[0], want, abs_tol, rel_tol);
  if (!ok) std::fprintf(stderr, "stage4 case FAILED: %s\n", name);
  CHECK(ok);
}

// ---- Reference kernels (NHWC, TFLite semantics) ----

float Activate(float v, uint32_t act) {
  switch (act) {
    case 1: return std::fmax(v, 0.f);
    case 2: return std::fmin(std::fmax(v, -1.f), 1.f);
    case 3: return std::fmin(std::fmax(v, 0.f), 6.f);
    case 4: return std::tanh(v);
    default: return v;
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

// Filter is [O, KH, KW, I] (groups = C / I) or, when `multiplier` > 0, [1, KH, KW, C * multiplier].
Floats RefConv(const Floats& x, const Ints& xd, const Floats& w, const Ints& wd, const Floats& bias,
               const Window& win, uint32_t act, int multiplier = 0) {
  const int n = xd[0], h = xd[1], wi = xd[2], c = xd[3];
  const int o = wd[multiplier ? 3 : 0], kh = wd[1], kw = wd[2], ic = wd[3];
  const int oh = OutSize(win.same, h, kh, win.sh, win.dh), ow = OutSize(win.same, wi, kw, win.sw, win.dw);
  const int pt = PadBefore(win.same, h, kh, win.sh, win.dh), pl = PadBefore(win.same, wi, kw, win.sw, win.dw);
  const int groups = multiplier ? c : c / ic;
  Floats y(static_cast<size_t>(n) * oh * ow * o);
  for (int b = 0; b < n; ++b)
    for (int i = 0; i < oh; ++i)
      for (int j = 0; j < ow; ++j)
        for (int co = 0; co < o; ++co) {
          float acc = bias.empty() ? 0.f : bias[co];
          for (int ky = 0; ky < kh; ++ky)
            for (int kx = 0; kx < kw; ++kx) {
              const int iy = i * win.sh - pt + ky * win.dh, ix = j * win.sw - pl + kx * win.dw;
              if (iy < 0 || iy >= h || ix < 0 || ix >= wi) continue;
              const float* xp = &x[((static_cast<size_t>(b) * h + iy) * wi + ix) * c];
              if (multiplier) {
                acc += xp[co / multiplier] * w[(static_cast<size_t>(ky) * kw + kx) * o + co];
              } else {
                const int g = co / (o / groups);
                for (int ci = 0; ci < ic; ++ci) {
                  acc += xp[g * ic + ci] * w[((static_cast<size_t>(co) * kh + ky) * kw + kx) * ic + ci];
                }
              }
            }
          y[((static_cast<size_t>(b) * oh + i) * ow + j) * o + co] = Activate(acc, act);
        }
  return y;
}

// Average pooling excludes the padding from the divisor, as TFLite does.
Floats RefPool(const Floats& x, const Ints& xd, int kh, int kw, const Window& win, bool average,
               uint32_t act) {
  const int n = xd[0], h = xd[1], wi = xd[2], c = xd[3];
  const int oh = OutSize(win.same, h, kh, win.sh, 1), ow = OutSize(win.same, wi, kw, win.sw, 1);
  const int pt = PadBefore(win.same, h, kh, win.sh, 1), pl = PadBefore(win.same, wi, kw, win.sw, 1);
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
              const float v = x[((static_cast<size_t>(b) * h + iy) * wi + ix) * c + ch];
              sum += v, best = std::fmax(best, v), ++count;
            }
          y[((static_cast<size_t>(b) * oh + i) * ow + j) * c + ch] =
              Activate(average ? sum / static_cast<float>(count) : best, act);
        }
  return y;
}

Floats RefFullyConnected(const Floats& x, int m, int k, const Floats& w, int n, const Floats& bias,
                         uint32_t act) {
  Floats y(static_cast<size_t>(m) * n);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      float acc = bias.empty() ? 0.f : bias[j];
      for (int t = 0; t < k; ++t) acc += x[static_cast<size_t>(i) * k + t] * w[static_cast<size_t>(j) * k + t];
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
    for (int k = 0; k < cols; ++k) y[r * cols + k] = std::exp(x[r * cols + k] - mx) / sum;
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
  o.stride_h = w.sh, o.stride_w = w.sw, o.dilation_h = w.dh, o.dilation_w = w.dw;
  o.fused_activation = act;
  return o;
}

void CaseBinary(const Backend& b, const char* name, LiteRtOpCode code, const Ints& ad, const Ints& bd,
                bool b_const, uint32_t act, uint32_t seed) {
  LiteRtSubgraphT g;
  Ints od(std::max(ad.size(), bd.size()), 1);
  for (size_t i = 0; i < od.size(); ++i) {
    const int a = i < ad.size() ? ad[ad.size() - 1 - i] : 1, c = i < bd.size() ? bd[bd.size() - 1 - i] : 1;
    od[od.size() - 1 - i] = std::max(a, c);
  }
  const Floats av = Random(Count(ad), seed, 0.5f, 2.f), bv = Random(Count(bd), seed + 1, 0.5f, 2.f);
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
    float r = code == kLiteRtOpCodeTflAdd ? x + z : code == kLiteRtOpCodeTflSub ? x - z
              : code == kLiteRtOpCodeTflMul ? x * z
              : code == kLiteRtOpCodeTflMaximum ? std::fmax(x, z)
              : code == kLiteRtOpCodeTflMinimum ? std::fmin(x, z) : x / z;
    want[i] = Activate(r, act);
  }
  std::vector<Floats> in = {av};
  if (!b_const) in.push_back(bv);
  Expect(name, b, g, in, want);
}

float RefUnary(LiteRtOpCode code, float v) {
  switch (code) {
    case kLiteRtOpCodeTflRelu6: return Activate(v, 3);
    case kLiteRtOpCodeTflReluN1To1: return Activate(v, 2);
    case kLiteRtOpCodeTflLogistic: return 1.f / (1.f + std::exp(-v));
    case kLiteRtOpCodeTflExp: return std::exp(v);
    case kLiteRtOpCodeTflLog: return std::log(v);
    case kLiteRtOpCodeTflSqrt: return std::sqrt(v);
    case kLiteRtOpCodeTflRsqrt: return 1.f / std::sqrt(v);
    case kLiteRtOpCodeTflNeg: return -v;
    case kLiteRtOpCodeTflAbs: return std::fabs(v);
    default: return std::tanh(v);
  }
}

void CaseUnary(const Backend& b, const char* name, LiteRtOpCode code, uint32_t seed,
               float lo = -9.f, float hi = 9.f) {
  LiteRtSubgraphT g;
  const Ints d = {2, 3, 4};
  LiteRtTensor x = Input(g, d), y = fake::AddTensor(g, d);
  fake::AddOp(g, code, {x}, y);
  g.outputs = {y};
  Floats xin = Random(Count(d), seed, lo, hi), want(xin.size());
  for (size_t i = 0; i < xin.size(); ++i) want[i] = RefUnary(code, xin[i]);
  Expect(name, b, g, {xin}, want);
}

void CaseFullyConnected(const Backend& b, const char* name, const Ints& xd, int n, bool bias, bool keep,
                        uint32_t act, uint32_t seed) {
  LiteRtSubgraphT g;
  const int k = xd.back(), m = static_cast<int>(Count(xd)) / k;
  const Floats w = Random(static_cast<size_t>(n) * k, seed + 1), bv = bias ? Random(n, seed + 2) : Floats{};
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

void CaseConv(const Backend& b, const char* name, const Ints& xd, const Ints& wd, bool bias,
              const Window& win, uint32_t act, uint32_t seed, int multiplier = 0) {
  LiteRtSubgraphT g;
  const int o = wd[multiplier ? 3 : 0];
  const Floats w = Random(Count(wd), seed + 1), bv = bias ? Random(o, seed + 2) : Floats{};
  LiteRtTensor x = Input(g, xd);
  std::vector<LiteRtTensor> ins = {x, fake::AddConstant(g, wd, w)};
  if (bias) ins.push_back(fake::AddConstant(g, {o}, bv));
  const Ints od = {xd[0], OutSize(win.same, xd[1], wd[1], win.sh, win.dh),
                   OutSize(win.same, xd[2], wd[2], win.sw, win.dw), o};
  LiteRtTensor y = fake::AddTensor(g, od);
  fake::OpOptions opts = Opts(win, act);
  opts.depth_multiplier = multiplier;
  fake::AddOp(g, multiplier ? kLiteRtOpCodeTflDepthwiseConv2d : kLiteRtOpCodeTflConv2d, ins, y, opts);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Expect(name, b, g, {xin}, RefConv(xin, xd, w, wd, bv, win, act, multiplier));
}

void CasePool(const Backend& b, const char* name, const Ints& xd, int kh, int kw, const Window& win,
              bool average, uint32_t act, uint32_t seed) {
  LiteRtSubgraphT g;
  LiteRtTensor x = Input(g, xd);
  const Ints od = {xd[0], OutSize(win.same, xd[1], kh, win.sh, 1), OutSize(win.same, xd[2], kw, win.sw, 1), xd[3]};
  LiteRtTensor y = fake::AddTensor(g, od);
  fake::OpOptions o = Opts(win, act);
  o.filter_h = kh, o.filter_w = kw;
  fake::AddOp(g, average ? kLiteRtOpCodeTflAveragePool2d : kLiteRtOpCodeTflMaxPool2d, {x}, y, o);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed, -2.f, 2.f);
  Expect(name, b, g, {xin}, RefPool(xin, xd, kh, kw, win, average, act));
}

void CaseSoftmax(const Backend& b, const char* name, const Ints& xd, uint32_t seed) {
  LiteRtSubgraphT g;
  LiteRtTensor x = Input(g, xd), y = fake::AddTensor(g, xd);
  fake::AddOp(g, kLiteRtOpCodeTflSoftmax, {x}, y);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed, -4.f, 4.f);
  Expect(name, b, g, {xin}, RefSoftmax(xin, static_cast<int>(Count(xd)) / xd.back(), xd.back()));
}

// reshape(x) followed by an add, to check that the reshaped value composes with later ops.
void CaseReshape(const Backend& b, const char* name, const Ints& xd, const Ints& od, uint32_t seed,
                 LiteRtOpCode code = kLiteRtOpCodeTflReshape) {
  LiteRtSubgraphT g;
  LiteRtTensor x = Input(g, xd), r = fake::AddTensor(g, od), y = fake::AddTensor(g, od);
  const Floats cv = Random(Count(od), seed + 1);
  std::vector<LiteRtTensor> in = {x};
  if (code == kLiteRtOpCodeTflExpandDims) in.push_back(fake::AddInt32Constant(g, {1}, {1}));
  fake::AddOp(g, code, in, r);
  fake::AddOp(g, kLiteRtOpCodeTflAdd, {r, fake::AddConstant(g, od, cv)}, y);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Floats want(xin.size());
  for (size_t i = 0; i < want.size(); ++i) want[i] = xin[i] + cv[i];
  Expect(name, b, g, {xin}, want);
}

void CaseConcat(const Backend& b, const char* name, const std::vector<Ints>& dims, int axis, uint32_t act,
                uint32_t seed) {
  LiteRtSubgraphT g;
  const int rank = static_cast<int>(dims[0].size()), ax = axis < 0 ? axis + rank : axis;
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
      for (size_t k = 0; k < chunk; ++k) want.push_back(Activate(data[t][o_i * chunk + k], act));
    }
  }
  Expect(name, b, g, data, want);
}

void CaseMean(const Backend& b, const char* name, const Ints& xd, const std::vector<int32_t>& axes,
              bool keep, uint32_t seed, bool is_sum = false) {
  LiteRtSubgraphT g;
  LiteRtTensor x = Input(g, xd);
  LiteRtTensor ax = fake::AddInt32Constant(g, {static_cast<int>(axes.size())}, axes);
  const int rank = static_cast<int>(xd.size());
  std::vector<bool> reduced(rank, false);
  for (int32_t a : axes) reduced[a < 0 ? a + rank : a] = true;
  Ints od;
  for (int i = 0; i < rank; ++i) {
    if (!reduced[i]) od.push_back(xd[i]);
    else if (keep) od.push_back(1);
  }
  LiteRtTensor y = fake::AddTensor(g, od);
  fake::OpOptions o;
  o.keep_dims = keep;
  fake::AddOp(g, is_sum ? kLiteRtOpCodeTflSum : kLiteRtOpCodeTflMean, {x, ax}, y, o);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Floats sum(Count(od), 0.f);
  size_t per_out = 1;
  for (int i = 0; i < rank; ++i) per_out *= reduced[i] ? static_cast<size_t>(xd[i]) : 1;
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

void CaseTranspose(const Backend& b, const char* name, const Ints& xd, const std::vector<int32_t>& perm,
                   uint32_t seed) {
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
  for (size_t i = rank - 1; i > 0; --i) xs[i - 1] = xs[i] * static_cast<size_t>(xd[i]);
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
void CasePad(const Backend& b, const char* name, const Ints& xd, const std::vector<int32_t>& pads,
             uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t rank = xd.size();
  Ints od(rank);
  for (size_t i = 0; i < rank; ++i) od[i] = xd[i] + pads[2 * i] + pads[2 * i + 1];
  LiteRtTensor x = Input(g, xd), y = fake::AddTensor(g, od);
  LiteRtTensor p = fake::AddInt32Constant(g, {static_cast<int>(rank), 2}, pads);
  fake::AddOp(g, kLiteRtOpCodeTflPad, {x, p}, y);
  g.outputs = {y};
  const Floats xin = Random(Count(xd), seed);
  Floats want(Count(od), 0.f);
  std::vector<size_t> os(rank, 1);
  for (size_t i = rank - 1; i > 0; --i) os[i - 1] = os[i] * static_cast<size_t>(od[i]);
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
  for (size_t i = d.size() - 1; i > 0; --i) s[i - 1] = s[i] * static_cast<size_t>(d[i]);
  return s;
}

void CaseSlice(const Backend& b, const char* name, const Ints& xd, const std::vector<int32_t>& begin,
               const std::vector<int32_t>& size, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t rank = xd.size();
  Ints od(rank);
  for (size_t i = 0; i < rank; ++i) od[i] = size[i] < 0 ? xd[i] - begin[i] : size[i];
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
      src += ((flat / os[d]) % static_cast<size_t>(od[d]) + static_cast<size_t>(begin[d])) * xs[d];
    }
    want[flat] = xin[src];
  }
  Expect(name, b, g, {xin}, want);
}

void CaseBroadcastTo(const Backend& b, const char* name, const Ints& xd, const std::vector<int32_t>& shape,
                     uint32_t seed) {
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
      if (xd[xi] != 1) src += ((flat / os[d]) % static_cast<size_t>(od[d])) * xs[xi];
    }
    want[flat] = xin[src];
  }
  Expect(name, b, g, {xin}, want);
}

// `start` is the TFLite start vector (clamped so the update fits); it is a runtime input when `runtime`.
void CaseDynamicUpdateSlice(const Backend& b, const char* name, const Ints& xd, const Ints& ud,
                            const std::vector<int32_t>& start, bool runtime, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t rank = xd.size();
  LiteRtTensor x = Input(g, xd), u = Input(g, ud), y = fake::AddTensor(g, xd), s = nullptr;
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
  for (size_t d = 0; d < rank; ++d) at[d] = static_cast<size_t>(std::min(std::max(start[d], 0), xd[d] - ud[d]));
  for (size_t flat = 0; flat < uin.size(); ++flat) {
    size_t dst = 0;
    for (size_t d = 0; d < rank; ++d) dst += ((flat / us[d]) % static_cast<size_t>(ud[d]) + at[d]) * xs[d];
    want[dst] = uin[flat];
  }
  std::vector<Floats> in = {xin, uin};
  if (runtime) in.push_back(Bits(start));
  Expect(name, b, g, in, want);
}

void CaseBatchMatmul(const Backend& b, const char* name, const Ints& xd, const Ints& yd, bool adj_x,
                     bool adj_y, bool y_const, uint32_t seed) {
  LiteRtSubgraphT g;
  const size_t rank = xd.size();
  const int m = adj_x ? xd[rank - 1] : xd[rank - 2], k = adj_x ? xd[rank - 2] : xd[rank - 1];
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
  const size_t batches = Count(od) / (static_cast<size_t>(m) * static_cast<size_t>(n));
  Floats want(Count(od), 0.f);
  for (size_t bi = 0; bi < batches; ++bi) {
    const float* xp = &xv[bi * static_cast<size_t>(xd[rank - 2]) * static_cast<size_t>(xd[rank - 1])];
    const float* yp = &yv[bi * static_cast<size_t>(yd[rank - 2]) * static_cast<size_t>(yd[rank - 1])];
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        float acc = 0.f;
        for (int t = 0; t < k; ++t) {
          const float a = adj_x ? xp[t * xd[rank - 1] + i] : xp[i * xd[rank - 1] + t];
          const float c = adj_y ? yp[j * yd[rank - 1] + t] : yp[t * yd[rank - 1] + j];
          acc += a * c;
        }
        want[(bi * static_cast<size_t>(m) + static_cast<size_t>(i)) * static_cast<size_t>(n) +
             static_cast<size_t>(j)] = acc;
      }
    }
  }
  std::vector<Floats> in = {xv};
  if (!y_const) in.push_back(yv);
  Expect(name, b, g, in, want, 1e-5f, 1e-4f);
}

// conv -> relu6 -> depthwise -> average pool -> reshape -> fully connected -> softmax in one program.
void CaseTinyNetwork(const Backend& b, uint32_t seed) {
  LiteRtSubgraphT g;
  const Ints xd = {2, 8, 8, 3}, w1d = {4, 3, 3, 3}, w2d = {1, 3, 3, 4};
  const Window same2{true, 2, 2, 1, 1}, same1{true, 1, 1, 1, 1}, valid2{false, 2, 2, 1, 1};
  const Floats w1 = Random(Count(w1d), seed + 1), b1 = Random(4, seed + 2), w2 = Random(Count(w2d), seed + 3),
               wf = Random(5 * 16, seed + 4), bf = Random(5, seed + 5);
  LiteRtTensor x = Input(g, xd);
  LiteRtTensor c1 = fake::AddTensor(g, {2, 4, 4, 4}), c2 = fake::AddTensor(g, {2, 4, 4, 4});
  LiteRtTensor p = fake::AddTensor(g, {2, 2, 2, 4}), r = fake::AddTensor(g, {2, 16});
  LiteRtTensor f = fake::AddTensor(g, {2, 5}), y = fake::AddTensor(g, {2, 5});
  fake::AddOp(g, kLiteRtOpCodeTflConv2d, {x, fake::AddConstant(g, w1d, w1), fake::AddConstant(g, {4}, b1)}, c1,
              Opts(same2, 3));
  fake::OpOptions dw = Opts(same1, 1);
  dw.depth_multiplier = 1;
  fake::AddOp(g, kLiteRtOpCodeTflDepthwiseConv2d, {c1, fake::AddConstant(g, w2d, w2)}, c2, dw);
  fake::OpOptions pool = Opts(valid2, 0);
  pool.filter_h = pool.filter_w = 2;
  fake::AddOp(g, kLiteRtOpCodeTflAveragePool2d, {c2}, p, pool);
  fake::AddOp(g, kLiteRtOpCodeTflReshape, {p}, r);
  fake::OpOptions fc;
  fake::AddOp(g, kLiteRtOpCodeTflFullyConnected, {r, fake::AddConstant(g, {5, 16}, wf), fake::AddConstant(g, {5}, bf)},
              f, fc);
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

// fp16 exercises the half literals of the fused clip and the half data type mapping.
void CaseHalf(const Backend& b) {
  {
    LiteRtSubgraphT g;
    const Ints xd = {1, 5, 5, 3}, wd = {4, 3, 3, 3};
    const Window same{true, 1, 1, 1, 1};
    const Floats w = Random(Count(wd), 201), bv = Random(4, 202);
    LiteRtTensor x = Input(g, xd), y = fake::AddTensor(g, {1, 5, 5, 4});
    fake::AddOp(g, kLiteRtOpCodeTflConv2d, {x, fake::AddConstant(g, wd, w), fake::AddConstant(g, {4}, bv)}, y,
                Opts(same, 3));
    g.outputs = {y};
    MakeHalf(g);
    const Floats xin = Random(Count(xd), 200, -3.f, 3.f);
    Expect("fp16 conv relu6", b, g, {xin},
           RefConv(RoundHalf(xin), xd, RoundHalf(w), wd, RoundHalf(bv), same, 3), 3e-2f, 3e-2f);
  }
  {
    LiteRtSubgraphT g;
    const Floats w = Random(4 * 6, 211), bv = Random(4, 212);
    LiteRtTensor x = Input(g, {3, 6}), f = fake::AddTensor(g, {3, 4}), y = fake::AddTensor(g, {3, 4});
    fake::OpOptions o;
    o.fused_activation = 2;
    fake::AddOp(g, kLiteRtOpCodeTflFullyConnected, {x, fake::AddConstant(g, {4, 6}, w), fake::AddConstant(g, {4}, bv)},
                f, o);
    fake::AddOp(g, kLiteRtOpCodeTflSoftmax, {f}, y);
    g.outputs = {y};
    MakeHalf(g);
    const Floats xin = Random(18, 210, -2.f, 2.f);
    Floats t = RefFullyConnected(RoundHalf(xin), 3, 6, RoundHalf(w), 4, RoundHalf(bv), 2);
    Expect("fp16 fully connected n1 to 1 softmax", b, g, {xin}, RefSoftmax(t, 3, 4), 2e-2f, 2e-2f);
  }
}

// Variants the lowering cannot express must stay on the host.
void CaseRejections(const Backend& b) {
  auto selected = [&](LiteRtSubgraphT& g) {
    LiteRtOpListT list;
    REQUIRE_OK(b.plugin_api->compiler_plugin_partition(b.plugin, b.soc.c_str(), &g, &list));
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
    LiteRtTensor x = Input(g, {2, 5}), w = fake::AddConstant(g, {3, 5}, Random(15, 1)), y = fake::AddTensor(g, {2, 3});
    fake::OpOptions o;
    o.weights_format = 1;
    fake::AddOp(g, kLiteRtOpCodeTflFullyConnected, {x, w}, y, o);
    CHECK(selected(g) == 0);  // shuffled weights
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {1, 5, 5, 3}), w = fake::AddConstant(g, {4, 3, 3, 3}, Random(108, 1));
    LiteRtTensor y = fake::AddTensor(g, {1, 4, 4, 4});  // SAME with stride 1 would give 5 x 5
    fake::AddOp(g, kLiteRtOpCodeTflConv2d, {x, w}, y, Opts(Window{}, 0));
    CHECK(selected(g) == 0);  // output size does not match the padding rule
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {1, 5, 5, 2}), w = fake::AddConstant(g, {1, 3, 3, 6}, Random(54, 1));
    LiteRtTensor y = fake::AddTensor(g, {1, 5, 5, 6});
    fake::OpOptions o = Opts(Window{}, 0);
    o.depth_multiplier = 2;  // 2 channels * 2 is 4, not 6
    fake::AddOp(g, kLiteRtOpCodeTflDepthwiseConv2d, {x, w}, y, o);
    CHECK(selected(g) == 0);
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 3, 4}), axes = Input(g, {1}), y = fake::AddTensor(g, {2, 4});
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
    LiteRtTensor a = Input(g, {2, 3}), c = Input(g, {2, 4}), y = fake::AddTensor(g, {2, 8});
    fake::OpOptions o;
    o.axis = 1;
    fake::AddOp(g, kLiteRtOpCodeTflConcatenation, {a, c}, y, o);
    CHECK(selected(g) == 0);  // 3 + 4 is not 8
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 3}), p = fake::AddInt32Constant(g, {2}, {0, 0}),
                 y = fake::AddTensor(g, {2, 3});
    fake::AddOp(g, kLiteRtOpCodeTflTranspose, {x, p}, y);
    CHECK(selected(g) == 0);  // not a permutation
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 3}), p = fake::AddInt32Constant(g, {2, 2}, {1, 1, 0, 0}),
                 y = fake::AddTensor(g, {4, 4});
    fake::AddOp(g, kLiteRtOpCodeTflPad, {x, p}, y);
    CHECK(selected(g) == 0);  // the paddings give 4 x 3, not 4 x 4
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 4, 5}), y = Input(g, {1, 5, 6}), out = fake::AddTensor(g, {2, 4, 6});
    fake::AddOp(g, kLiteRtOpCodeTflBatchMatmul, {x, y}, out);
    CHECK(selected(g) == 0);  // MIGraphX dot does not broadcast the batch dims
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {4}), bg = fake::AddInt32Constant(g, {1}, {1}), sz = fake::AddInt32Constant(g, {1}, {5}),
                 y = fake::AddTensor(g, {5});
    fake::AddOp(g, kLiteRtOpCodeTflSlice, {x, bg, sz}, y);
    CHECK(selected(g) == 0);  // runs past the end of the axis
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {3}), s = fake::AddInt32Constant(g, {1}, {4}), y = fake::AddTensor(g, {4});
    fake::AddOp(g, kLiteRtOpCodeTflBroadcastTo, {x, s}, y);
    CHECK(selected(g) == 0);  // 3 does not broadcast to 4
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 4}), u = Input(g, {1, 2}), s = Input(g, {2}), y = fake::AddTensor(g, {2, 4});
    s->type.element_type = kLiteRtElementTypeInt32;
    fake::AddOp(g, kLiteRtOpCodeTflDynamicUpdateSlice, {x, u, s}, y);
    CHECK(selected(g) == 0);  // two axes are partially updated
  }
  {
    LiteRtSubgraphT g;
    LiteRtTensor x = Input(g, {2, 4}), u = Input(g, {2, 2}), s = Input(g, {3}), y = fake::AddTensor(g, {2, 4});
    s->type.element_type = kLiteRtElementTypeInt32;
    fake::AddOp(g, kLiteRtOpCodeTflDynamicUpdateSlice, {x, u, s}, y);
    CHECK(selected(g) == 0);  // the start vector must have one entry per axis
  }
}

}  // namespace

int main(int argc, char** argv) {
  const Config cfg = ParseArgs(argc, argv);
  unsetenv("MIGRAPHX_MOCK_GPU");
  const auto* p = QueryPlugin(OpenLib(cfg.plugin_lib));
  LiteRtCompilerPlugin plugin = nullptr;
  REQUIRE_OK(p->create_compiler_plugin(fake::CompilerContext(), &plugin, nullptr, nullptr));
  const auto* d = QueryDispatch(OpenLib(cfg.dispatch_lib));
  REQUIRE_OK(d->initialize(fake::RuntimeContext(), nullptr, nullptr));
  const Backend b{p, plugin, d, cfg.soc_model};

  // Broadcasting and fused activations.
  CaseBinary(b, "add row broadcast", kLiteRtOpCodeTflAdd, {2, 3, 4}, {4}, true, 0, 1);
  CaseBinary(b, "mul double broadcast", kLiteRtOpCodeTflMul, {2, 3, 1}, {1, 4}, false, 0, 2);
  CaseBinary(b, "sub scalar constant", kLiteRtOpCodeTflSub, {2, 3}, {}, true, 0, 3);
  CaseBinary(b, "div same shape", kLiteRtOpCodeTflDiv, {2, 3}, {2, 3}, false, 0, 4);
  for (uint32_t act = 1; act <= 4; ++act) {
    CaseBinary(b, "add fused activation", kLiteRtOpCodeTflAdd, {3, 5}, {3, 5}, false, act, 10 + act);
  }
  CaseBinary(b, "mul fused relu6", kLiteRtOpCodeTflMul, {2, 3}, {3}, true, 3, 20);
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
  CaseBinary(b, "maximum row broadcast", kLiteRtOpCodeTflMaximum, {2, 3, 4}, {4}, true, 0, 22);
  CaseBinary(b, "minimum two inputs", kLiteRtOpCodeTflMinimum, {3, 5}, {3, 5}, false, 0, 23);
  CaseBinary(b, "maximum scalar constant", kLiteRtOpCodeTflMaximum, {2, 3}, {}, true, 0, 24);

  CaseFullyConnected(b, "fully connected bias", {3, 5}, 4, true, false, 0, 40);
  CaseFullyConnected(b, "fully connected relu no bias", {3, 5}, 4, false, false, 1, 41);
  CaseFullyConnected(b, "fully connected flatten", {2, 3, 5}, 4, true, false, 0, 42);
  CaseFullyConnected(b, "fully connected keep dims", {2, 3, 5}, 4, true, true, 3, 43);

  const Window same{true, 1, 1, 1, 1}, same2{true, 2, 2, 1, 1}, valid2{false, 2, 2, 1, 1},
      dil2{true, 1, 1, 2, 2}, mixed{true, 2, 1, 1, 1};
  CaseConv(b, "conv same", {1, 5, 5, 3}, {4, 3, 3, 3}, false, same, 0, 50);
  CaseConv(b, "conv valid stride 2", {2, 7, 7, 3}, {4, 3, 3, 3}, true, valid2, 0, 51);
  CaseConv(b, "conv same stride 2 asymmetric", {1, 6, 6, 2}, {3, 3, 3, 2}, true, same2, 3, 52);
  CaseConv(b, "conv dilation 2", {1, 7, 7, 2}, {3, 3, 3, 2}, false, dil2, 0, 53);
  CaseConv(b, "conv 1x1", {1, 4, 4, 5}, {6, 1, 1, 5}, true, same, 1, 54);
  CaseConv(b, "conv mixed strides", {1, 7, 8, 2}, {3, 3, 2, 2}, true, mixed, 0, 55);
  CaseConv(b, "grouped conv", {1, 5, 5, 4}, {4, 3, 3, 2}, true, same, 0, 56);
  CaseConv(b, "depthwise same", {1, 5, 5, 2}, {1, 3, 3, 4}, false, same, 0, 60, 2);
  CaseConv(b, "depthwise valid stride 2", {2, 7, 7, 3}, {1, 3, 3, 3}, true, valid2, 1, 61, 1);
  CaseConv(b, "depthwise relu6", {1, 6, 6, 4}, {1, 3, 3, 4}, true, same2, 3, 62, 1);

  CasePool(b, "average pool same", {1, 5, 5, 3}, 3, 3, same2, true, 0, 70);
  CasePool(b, "average pool valid", {2, 6, 6, 2}, 2, 2, valid2, true, 0, 71);
  CasePool(b, "max pool same", {1, 5, 5, 3}, 3, 3, same, false, 0, 72);
  CasePool(b, "max pool valid relu", {2, 6, 6, 2}, 2, 2, valid2, false, 1, 73);

  CaseSoftmax(b, "softmax 2d", {3, 6}, 80);
  CaseSoftmax(b, "softmax 3d", {2, 2, 5}, 81);
  CaseReshape(b, "reshape to 2d", {2, 3, 4}, {6, 4}, 90);
  CaseReshape(b, "reshape to 3d", {2, 12}, {2, 3, 4}, 91);
  CaseReshape(b, "squeeze", {2, 1, 3, 1}, {2, 3}, 92, kLiteRtOpCodeTflSqueeze);
  CaseReshape(b, "expand dims", {2, 3}, {2, 1, 3}, 93, kLiteRtOpCodeTflExpandDims);
  CaseTranspose(b, "transpose 2d", {3, 4}, {1, 0}, 94);
  CaseTranspose(b, "transpose 4d", {2, 3, 4, 5}, {0, 2, 3, 1}, 95);
  CasePad(b, "pad nhwc spatial", {1, 3, 4, 2}, {0, 0, 1, 1, 2, 0, 0, 0}, 96);
  CasePad(b, "pad rank 2", {2, 3}, {1, 2, 0, 3}, 97);
  CaseBatchMatmul(b, "batch matmul", {3, 4, 5}, {3, 5, 6}, false, false, false, 98);
  CaseBatchMatmul(b, "batch matmul adj y const", {2, 4, 5}, {2, 6, 5}, false, true, true, 99);
  CaseBatchMatmul(b, "batch matmul adj x", {2, 5, 4}, {2, 5, 3}, true, false, false, 103);
  CaseBatchMatmul(b, "matmul 2d", {4, 5}, {5, 3}, false, false, true, 104);
  CaseSlice(b, "slice last axis head", {1, 1, 2, 576}, {0, 0, 0, 0}, {1, 1, 2, 448}, 130);
  CaseSlice(b, "slice last axis tail", {1, 1, 2, 576}, {0, 0, 0, 448}, {1, 1, 2, 64}, 131);
  CaseSlice(b, "slice two axes", {4, 6}, {1, 2}, {2, 3}, 132);
  CaseSlice(b, "slice size -1", {4, 5}, {1, 0}, {-1, -1}, 133);
  CaseBroadcastTo(b, "broadcast to gqa heads", {1, 2, 1, 3, 4}, {1, 2, 7, 3, 4}, 134);
  CaseBroadcastTo(b, "broadcast to lower rank input", {4}, {2, 3, 4}, 135);
  CaseBroadcastTo(b, "broadcast to column", {3, 1}, {3, 5}, 136);
  CaseDynamicUpdateSlice(b, "dus decode step", {1, 10, 2, 4}, {1, 1, 2, 4}, {0, 3, 0, 0}, true, 140);
  CaseDynamicUpdateSlice(b, "dus prefill chunk", {1, 10, 2, 4}, {1, 4, 2, 4}, {0, 5, 0, 0}, true, 141);
  CaseDynamicUpdateSlice(b, "dus constant start", {1, 10, 2, 4}, {1, 3, 2, 4}, {0, 2, 0, 0}, false, 142);
  CaseDynamicUpdateSlice(b, "dus start clamped high", {1, 10, 2, 4}, {1, 4, 2, 4}, {0, 100, 0, 0}, true, 143);
  CaseDynamicUpdateSlice(b, "dus start clamped low", {1, 10, 2, 4}, {1, 2, 2, 4}, {0, -5, 0, 0}, true, 144);
  CaseDynamicUpdateSlice(b, "dus last axis", {2, 3, 5}, {2, 3, 2}, {0, 0, 2}, true, 145);
  CaseDynamicUpdateSlice(b, "dus whole operand", {2, 3}, {2, 3}, {0, 0}, true, 146);
  CaseDynamicUpdateSlice(b, "dus 2d", {6, 3}, {2, 3}, {4, 0}, false, 147);
  CaseConcat(b, "concat axis 1", {{2, 3}, {2, 2}, {2, 4}}, 1, 0, 100);
  CaseConcat(b, "concat last axis relu", {{2, 2, 3}, {2, 2, 2}}, -1, 1, 101);
  CaseConcat(b, "concat axis 0", {{1, 4}, {2, 4}}, 0, 0, 102);
  CaseMean(b, "global average pool", {2, 3, 4, 5}, {1, 2}, true, 110);
  CaseMean(b, "mean drop dims", {2, 3, 4, 5}, {1, 2}, false, 111);
  CaseMean(b, "mean last axis", {2, 3, 4}, {-1}, false, 112);
  CaseMean(b, "sum keep dims", {2, 3, 4}, {0, 2}, true, 113, true);
  CaseMean(b, "sum drop dims", {2, 3, 4, 5}, {1}, false, 114, true);
  CaseTinyNetwork(b, 120);
  if (!cfg.using_mock) CaseHalf(b);  // the mock evaluates fp32 only
  CaseRejections(b);

  p->destroy_compiler_plugin(plugin);
  if (cfg.using_mock) CHECK(MockLiveHandles(cfg) == 0);
  return Finish("stage4_ops");
}
