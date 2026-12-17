/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/examples/gemma4/gemma4_weights.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/strings/strip.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/perfetto_session.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "perfetto/tracing/track_event.h"  // from @perfetto

namespace litert::tensor::examples::gemma4 {

std::optional<std::string> GetGemma4ModelName(
    const absl::string_view checkpoint_name) {
  absl::string_view name = checkpoint_name;
  // `compressed-tensors` packs `<module>.weight` into
  // `<module>.weight_{packed,scale,zero_point,shape}`, which the loader reads
  // together when asked for `<module>.weight`.
  if (absl::ConsumeSuffix(&name, "_packed")) {
    if (!absl::EndsWith(name, ".weight")) {
      return std::nullopt;
    }
  } else if (absl::EndsWith(name, ".weight_scale") ||
             absl::EndsWith(name, ".weight_zero_point") ||
             absl::EndsWith(name, ".weight_shape")) {
    return std::nullopt;
  }

  // Multimodal checkpoints nest the text model.
  std::string model_name;
  if (absl::ConsumePrefix(&name, "model.language_model.") ||
      absl::ConsumePrefix(&name, "language_model.model.")) {
    model_name = absl::StrCat("model.", name);
  } else {
    absl::ConsumePrefix(&name, "language_model.");
    model_name = std::string(name);
  }
  if (model_name == "lm_head.weight") {
    return model_name;
  }

  // Only the text model weights are used.
  static constexpr absl::string_view kTextModules[] = {
      "layers.",
      "embed_tokens.",
      "embed_tokens_per_layer.",
      "norm.",
      "per_layer_model_projection.",
      "per_layer_projection_norm.",
  };
  absl::string_view module = model_name;
  if (!absl::ConsumePrefix(&module, "model.") ||
      absl::c_none_of(kTextModules, [&](absl::string_view prefix) {
        return absl::StartsWith(module, prefix);
      })) {
    return std::nullopt;
  }
  return model_name;
}

absl::flat_hash_map<std::string, std::string> GetGemma4WeightMapping(
    const absl::Span<const std::string> checkpoint_names) {
  absl::flat_hash_map<std::string, std::string> mapping;
  for (const std::string& checkpoint_name : checkpoint_names) {
    if (std::optional<std::string> model_name =
            GetGemma4ModelName(checkpoint_name)) {
      // The packed weights are loaded through their logical name.
      absl::string_view loaded_name = checkpoint_name;
      absl::ConsumeSuffix(&loaded_name, "_packed");
      mapping.emplace(loaded_name, *std::move(model_name));
    }
  }
  return mapping;
}

absl::StatusOr<TensorHandle> Gemma4WeightHooks::OnNotFound(
    TensorMapping& mapping, absl::string_view model_name) {
  if (model_name == "lm_head.weight" && tie_word_embeddings_) {
    // A clone, not the embedding tensor itself: the hooks convert the LM head
    // for the graph while the embedding table keeps the host format, and
    // neither sees the other's buffer replaced.
    LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle embed_tokens,
                                mapping.Get("model.embed_tokens.weight"));
    TensorHandle lm_head = embed_tokens.ShallowClone();
    lm_head.SetName(std::string(model_name));
    return lm_head;
  }
  return TensorMappingHooks::OnNotFound(mapping, model_name);
}

absl::Status FallbackBF16ToFp32Hooks::OnLoaded(absl::string_view model_name,
                                               TensorHandle& weight) {
  if (weight.GetType() != Type::kBF16 ||
      host_only_weights_.contains(model_name)) {
    return absl::OkStatus();
  }
  TRACE_EVENT(kTensorApiCategory, "FallbackBF16ToFp32");
  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & buffer, weight.GetBuffer());
  std::shared_ptr<OwningCpuBuffer> fp32_buf =
      OwningCpuBuffer::Copy<Type::kFP32>(buffer.Lock().As<const bf16_t>());
  if (fp32_buf == nullptr) {
    return absl::ResourceExhaustedError(absl::StrCat(
        "Failed to allocate FP32 buffer for weight ", weight.GetName()));
  }
  weight.SetType(Type::kFP32);
  weight.SetBuffer(fp32_buf);
  return absl::OkStatus();
}

namespace {

// Smallest normal FP16 value (2^-14). XNNPACK converts blockwise scales to
// FP16, where smaller scales lose precision or flush to zero and larger ones
// than `kMaxFp16` overflow. This floor keeps them valid on every XNNPACK
// version.
constexpr float kMinFp16Normal = 6.103515625e-5f;
constexpr float kMaxFp16 = 65504.0f;

// Returns `scale` clamped to [min_scale, max_scale], or `min_scale` if it isn't
// finite (NaN or +/-inf).
float ClampScale(const float scale, const float min_scale,
                 const float max_scale) {
  return std::isfinite(scale) ? std::clamp(scale, min_scale, max_scale)
                              : min_scale;
}

// Returns `scale`, or 0 if it isn't finite.
float ZeroIfNotFinite(const float scale) {
  return std::isfinite(scale) ? scale : 0.0f;
}

// Returns a copy of `quantization` with `scales`.
std::shared_ptr<PerChannelAffineQuantization> WithScales(
    const PerChannelAffineQuantization& quantization,
    std::vector<float> scales) {
  auto copy = std::make_shared<PerChannelAffineQuantization>(quantization);
  copy->scales = std::move(scales);
  return copy;
}

// Returns an eager copy of the materialized `quantization` with `scales`. A
// copy constructed one would keep the lazy spec of `quantization`, and
// `ReleaseMaterializedData()` would then restore the original scales.
std::shared_ptr<BlockwiseQuantization> WithScales(
    const BlockwiseQuantization& quantization, std::vector<float> scales) {
  auto copy = std::make_shared<BlockwiseQuantization>(
      std::move(scales), quantization.zero_points, quantization.block_size,
      quantization.quantized_dimension);
  copy->block_shape = quantization.block_shape;
  copy->scales_tensor_name = quantization.scales_tensor_name;
  // Lets backends skip sanitizing normal FP16 scales again.
  copy->SetPreSanitized(absl::c_all_of(copy->scales, [](const float scale) {
    return scale >= kMinFp16Normal && scale <= kMaxFp16;
  }));
  return copy;
}

// Replaces the scales of `quantization` with `sanitize(scale)` and returns the
// number of changed scales.
//
// Other tensors may share `quantization` (e.g. a tied LM head cloned from the
// embedding table), so it isn't modified: `weight` gets a sanitized copy if
// some scale changes.
template <class QuantizationT, class Sanitize>
int SanitizeScales(TensorHandle& weight, const QuantizationT& quantization,
                   Sanitize sanitize) {
  // NaN != NaN, but non-finite scales always sanitize to finite ones.
  const int changed = static_cast<int>(absl::c_count_if(
      quantization.scales,
      [&](const float scale) { return sanitize(scale) != scale; }));
  if (changed == 0) {
    return 0;
  }
  std::vector<float> scales(quantization.scales.size());
  absl::c_transform(quantization.scales, scales.begin(), sanitize);
  weight.SetQuantization(WithScales(quantization, std::move(scales)));
  return changed;
}

}  // namespace

absl::Status SanitizeQuantizedScalesHooks::OnLoaded(
    const absl::string_view model_name, TensorHandle& weight) {
  const std::shared_ptr<const Quantization> quantization =
      std::as_const(weight).GetQuantization();
  if (quantization == nullptr) {
    return absl::OkStatus();
  }
  int changed = 0;
  if (absl::StatusOr<const PerChannelAffineQuantization&> per_channel =
          quantization->As<const PerChannelAffineQuantization>();
      per_channel.ok()) {
    changed = SanitizeScales(weight, *per_channel, [](const float scale) {
      return ClampScale(scale, std::numeric_limits<float>::min(),
                        std::numeric_limits<float>::max());
    });
  } else if (absl::StatusOr<const BlockwiseQuantization&> blockwise =
                 quantization->As<const BlockwiseQuantization>();
             blockwise.ok()) {
    if (blockwise->IsPreSanitized()) {
      // The scales are finite and in the FP16 range: there's nothing to clamp,
      // and lazy ones can stay unmaterialized.
      return absl::OkStatus();
    }
    blockwise->EnsureMaterialized();
    if (clamp_blockwise_to_fp16_ && !host_only_weights_.contains(model_name)) {
      changed = SanitizeScales(weight, *blockwise, [](const float scale) {
        return ClampScale(scale, kMinFp16Normal, kMaxFp16);
      });
    } else {
      changed = SanitizeScales(weight, *blockwise, ZeroIfNotFinite);
    }
  }
  if (changed > 0) {
    ABSL_LOG(INFO) << "Clamped " << changed << " quantization scales of "
                   << model_name;
  }
  return absl::OkStatus();
}

}  // namespace litert::tensor::examples::gemma4
