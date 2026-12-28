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

#include "litert/vendors/nvidia/compiler/dsa_plugin.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>

#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/compiler/plugin_fields.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/dsa_attention.h"

namespace litert::nvidia {
namespace {

using nvinfer1::DataType;
using nvinfer1::DynamicPluginTensorDesc;
using nvinfer1::PluginTensorDesc;
using plugin_fields::IntFields;
using plugin_fields::Report;

// The two plugins differ in their shape expressions, serialized fields and
// launch argument order. They share the same cache binding and validation.
struct Indexer {
  using Params = DsaIndexerPluginParams;
  using Launch = LiteRtNvidiaDsaIndexerParams;
  static constexpr auto kName = kDsaIndexerPluginName;
  static constexpr auto kFields = dsa_internal::kIndexerFields;
  static constexpr auto ToFields = DsaIndexerPluginToFields;
  static constexpr auto FromFields = DsaIndexerPluginFromFields;
  static constexpr auto NumInputs = DsaIndexerPluginNumInputs;
  static constexpr auto OutputTypes = DsaIndexerPluginOutputTypes;
  static constexpr auto Resolve = DsaIndexerPluginResolve;
  static constexpr auto Workspace = LiteRtNvidiaDsaIndexerWorkspaceBytes;
  static constexpr auto Create = CreateDsaIndexerPlugin;
  static constexpr int kFirstCache = 6;
  static int NumOutputs(const Params&) { return 2; }

  static int Shapes(const Params& p, const nvinfer1::DimsExprs* in,
                    nvinfer1::DimsExprs* out, nvinfer1::IExprBuilder& expr) {
    out[0].nbDims = 3;
    out[0].d[0] = in[0].d[0];
    out[0].d[1] = in[0].d[1];
    out[0].d[2] = expr.constant(p.topk);
    out[1] = in[kFirstCache];
    return out[0].d[2] == nullptr;
  }

  static bool OutputShape(const Launch& p, const nvinfer1::Dims& dims) {
    return dsa_internal::Shape(dims, {p.batch, p.rows, p.topk});
  }

  static cudaError_t Run(const Launch& p, const void* const* in,
                         void* const* out, void* workspace, cudaStream_t stream) {
    return LiteRtNvidiaLaunchDsaIndexer(
        &p, in[0], in[1], in[2], static_cast<const float*>(in[3]),
        static_cast<const float*>(in[4]), static_cast<const float*>(in[5]),
        out[1], static_cast<const int32_t*>(in[7]),
        static_cast<int32_t*>(out[0]), workspace, stream);
  }
};

struct Attention {
  using Params = DsaSparseAttentionPluginParams;
  using Launch = LiteRtNvidiaDsaAttentionParams;
  static constexpr auto kName = kDsaSparseAttentionPluginName;
  static constexpr auto kFields = dsa_internal::kAttentionFields;
  static constexpr auto ToFields = DsaSparseAttentionPluginToFields;
  static constexpr auto FromFields = DsaSparseAttentionPluginFromFields;
  static constexpr auto NumInputs = DsaSparseAttentionPluginNumInputs;
  static constexpr auto OutputTypes = DsaSparseAttentionPluginOutputTypes;
  static constexpr auto Resolve = DsaSparseAttentionPluginResolve;
  static constexpr auto Workspace = LiteRtNvidiaDsaAttentionWorkspaceBytes;
  static constexpr auto Create = CreateDsaSparseAttentionPlugin;
  static constexpr int kFirstCache = 1;
  static int NumOutputs(const Params& p) { return p.has_write ? 3 : 1; }

  static int Shapes(const Params& p, const nvinfer1::DimsExprs* in,
                    nvinfer1::DimsExprs* out, nvinfer1::IExprBuilder&) {
    for (int i = 0; i < NumOutputs(p); ++i) out[i] = in[i];
    return 0;
  }

  static bool OutputShape(const Launch& p, const nvinfer1::Dims& dims) {
    return dsa_internal::Shape(dims, {p.batch, p.rows, p.q_heads, p.head_dim});
  }

  static cudaError_t Run(const Launch& p, const void* const* in,
                         void* const* out, void* workspace, cudaStream_t stream) {
    // Only the optional write kernel accepts mutable caches, and it receives
    // the outputs. Attention always reads through const pointers.
    return LiteRtNvidiaLaunchDsaSparseAttention(
        &p, in[0], p.write ? out[1] : const_cast<void*>(in[1]),
        p.write ? out[2] : const_cast<void*>(in[2]),
        static_cast<const int32_t*>(in[3]), static_cast<const int32_t*>(in[4]),
        p.write ? in[5] : nullptr, p.write ? in[6] : nullptr, out[0], workspace,
        stream);
  }
};

template <class Op>
class DsaPlugin final : public plugin_fields::PluginBase<Op::kFields.size()> {
  using Base = plugin_fields::PluginBase<Op::kFields.size()>;
  using Launch = typename Op::Launch;

 public:
  explicit DsaPlugin(const typename Op::Params& params) noexcept
      : Base(IntFields<Op::kFields.size()>(Op::kFields)), params_(params) {
    const auto values = Op::ToFields(params);
    for (size_t i = 0; i < values.size(); ++i) this->fields_[i] = values[i];
  }
  nvinfer1::IPluginV3* clone() noexcept override {
    return new (std::nothrow) DsaPlugin(params_);
  }
  const char* getPluginName() const noexcept override { return Op::kName; }
  int32_t NumInputs() const noexcept override { return Op::NumInputs(params_); }
  int32_t getNbOutputs() const noexcept override {
    return Op::NumOutputs(params_);
  }

  int32_t getOutputDataTypes(DataType* out, int32_t n_out, const DataType* in,
                             int32_t n_in) const noexcept override {
    return Op::OutputTypes(params_, in, n_in, out, n_out) ? 0 : 1;
  }

  bool supportsFormatCombination(
      int32_t pos, const DynamicPluginTensorDesc* io, int32_t n_in,
      int32_t n_out) noexcept override {
    if (!io || n_in != NumInputs() || n_out != getNbOutputs() || pos < 0 ||
        pos >= n_in + n_out ||
        io[pos].desc.format != nvinfer1::TensorFormat::kLINEAR) {
      return false;
    }
    DataType in[8], out[3];
    for (int i = 0; i <= pos && i < n_in; ++i) in[i] = io[i].desc.type;
    if (pos < n_in) return dsa_internal::InputType(params_, in, pos);
    return Op::OutputTypes(params_, in, n_in, out, n_out) &&
           out[pos - n_in] == io[pos].desc.type;
  }

  int32_t getOutputShapes(const nvinfer1::DimsExprs* in, int32_t n_in,
                          const nvinfer1::DimsExprs*, int32_t n_shapes,
                          nvinfer1::DimsExprs* out, int32_t n_out,
                          nvinfer1::IExprBuilder& expr) noexcept override {
    if (!in || !out || n_shapes != 0 || n_in != NumInputs() ||
        n_out != getNbOutputs() || in[0].nbDims != 4) {
      return 1;
    }
    return Op::Shapes(params_, in, out, expr);
  }

  int32_t configurePlugin(const DynamicPluginTensorDesc* in, int32_t n_in,
                          const DynamicPluginTensorDesc* out,
                          int32_t n_out) noexcept override {
    Launch launch;
    if (!out || n_out != getNbOutputs()) return 1;
    return ResolveMax(in, n_in, &launch) ? 0 : 1;
  }

  size_t getWorkspaceSize(const DynamicPluginTensorDesc* in, int32_t n_in,
                          const DynamicPluginTensorDesc*,
                          int32_t n_out) const noexcept override {
    Launch launch;
    if (n_out != getNbOutputs() || !ResolveMax(in, n_in, &launch)) return 0;
    return Op::Workspace(&launch);
  }

  int32_t onShapeChange(const PluginTensorDesc* in, int32_t n_in,
                        const PluginTensorDesc* out,
                        int32_t n_out) noexcept override {
    Launch launch;
    if (n_in != NumInputs() || n_out != getNbOutputs() || !out ||
        !Op::Resolve(params_, in, n_in, &launch) ||
        !Op::OutputShape(launch, out[0].dims)) {
      return 1;
    }
    DataType types[8], expected[3];
    for (int i = 0; i < n_in; ++i) types[i] = in[i].type;
    if (!Op::OutputTypes(params_, types, n_in, expected, n_out)) return 1;
    for (int i = 0; i < n_out; ++i) {
      if (out[i].type != expected[i] ||
          out[i].format != nvinfer1::TensorFormat::kLINEAR) {
        return 1;
      }
      if (i == 0) continue;
      const auto& cache = in[Op::kFirstCache + i - 1].dims;
      if (out[i].dims.nbDims != cache.nbDims) return 1;
      for (int j = 0; j < cache.nbDims; ++j) {
        if (out[i].dims.d[j] != cache.d[j]) return 1;
      }
    }
    return 0;
  }

  int32_t enqueue(const PluginTensorDesc* in_desc,
                  const PluginTensorDesc* out_desc, const void* const* in,
                  void* const* out, void* workspace,
                  cudaStream_t stream) noexcept override {
    Launch launch;
    if (!in || !out || !out_desc || !workspace ||
        !Op::Resolve(params_, in_desc, NumInputs(), &launch)) {
      return 1;
    }
    for (int i = 0; i < NumInputs(); ++i) {
      if (!in[i]) return 1;
    }
    for (int i = 0; i < getNbOutputs(); ++i) {
      if (!out[i]) return 1;
    }
    // Preserve cache rows not written by this step for out-of-place bindings.
    for (int i = 1; i < getNbOutputs(); ++i) {
      const int j = Op::kFirstCache + i - 1;
      if (out[i] == in[j]) continue;
      const size_t bytes = plugin_fields::Volume(in_desc[j].dims) *
                           plugin_fields::ElementBytes(in_desc[j].type);
      const auto status = cudaMemcpyAsync(out[i], in[j], bytes,
                                          cudaMemcpyDeviceToDevice, stream);
      if (status != cudaSuccess) return Report(Op::kName, status);
    }
    return Report(Op::kName, Op::Run(launch, in, out, workspace, stream));
  }

 private:
  bool ResolveMax(const DynamicPluginTensorDesc* in, int n_in,
                  Launch* launch) const noexcept {
    if (!in || n_in != NumInputs()) return false;
    PluginTensorDesc max_in[8];
    for (int i = 0; i < n_in; ++i) {
      max_in[i] = in[i].desc;
      max_in[i].dims = in[i].max;
    }
    return Op::Resolve(params_, max_in, n_in, launch);
  }
  const typename Op::Params params_;
};

template <class Op>
class Creator final : public nvinfer1::IPluginCreatorV3One {
 public:
  const char* getPluginName() const noexcept override { return Op::kName; }
  const char* getPluginVersion() const noexcept override {
    return plugin_fields::kPluginVersion;
  }
  const char* getPluginNamespace() const noexcept override {
    return plugin_fields::kPluginNamespace;
  }
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
    return fields_.Collection();
  }
  nvinfer1::IPluginV3* createPlugin(
      const char*, const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase) noexcept override {
    typename Op::Params params;
    return Op::FromFields(fields, &params) ? Op::Create(params) : nullptr;
  }

 private:
  IntFields<Op::kFields.size()> fields_{Op::kFields};
};

using DsaIndexerCreator = Creator<Indexer>;
using DsaAttentionCreator = Creator<Attention>;

}  // namespace

nvinfer1::IPluginV3* CreateDsaIndexerPlugin(
    const DsaIndexerPluginParams& params) noexcept {
  if (params.topk < 1 || params.topk > 2048 || params.norm_eps < 0 ||
      !std::isfinite(params.norm_eps) || !std::isfinite(params.weight_scale)) {
    return nullptr;
  }
  return new (std::nothrow) DsaPlugin<Indexer>(params);
}

nvinfer1::IPluginV3* CreateDsaSparseAttentionPlugin(
    const DsaSparseAttentionPluginParams& params) noexcept {
  if (!std::isfinite(params.scale)) return nullptr;
  return new (std::nothrow) DsaPlugin<Attention>(params);
}

void EnsureDsaPluginsRegistered() noexcept {}

REGISTER_TENSORRT_PLUGIN(DsaIndexerCreator);
REGISTER_TENSORRT_PLUGIN(DsaAttentionCreator);

}  // namespace litert::nvidia
