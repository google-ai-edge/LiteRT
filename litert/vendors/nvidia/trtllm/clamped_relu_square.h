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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_CLAMPED_RELU_SQUARE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_CLAMPED_RELU_SQUARE_H_

// odml.clamped_relu_square as native TensorRT layers, no plugin, so the
// builder can fuse it into the layers around it:
//   limit > 0:  out = max(0, limit * tanh(clamp(x / limit, -20, 20)))^2
//   limit <= 0: out = max(0, x)^2
// tanh is odd and tanh(20) rounds to 1, so for limit > 0 this is
//   (limit * tanh(clamp(x, 0, 20 * limit) / limit))^2
// for every x but NaN: a clip, a scaled tanh and a product.
//
// On an FP16 or BF16 tensor the layers run in FP32 between two casts, so the
// tensor's type rounds the result once, as a kernel's store does. Left in
// BF16, the rounding of the tanh alone (half a unit in the last place of 8
// bits, 0.4%) doubles in the square.

#include <algorithm>
#include <cmath>

#include "NvInfer.h"

namespace litert::nvidia::clamped_relu_square {

// The layers of one activation.
struct Plan {
  // The tanh clamp; 0 for none (a plain squared ReLU).
  float limit = 0.0f;
  // With a limit: one kSCALED_TANH layer, or else its decomposition into a
  // product, a kTANH and a product.
  bool scaled_tanh = true;
  // A last clip to [0, 65500]: FP16 tensors whose squares can overflow.
  bool saturate = false;
  // The clip before the tanh, [0, clip_max], and the tanh's input scale.
  float clip_max = 0.0f;
  float inv_limit = 0.0f;
  // FP16 and BF16 tensors: the layers in FP32, between a cast and a cast
  // back. Off: the layers in the tensor's type.
  bool widen = true;
};

// `half_tensor`: the activation's tensor is FP16.
inline Plan MakePlan(float limit, bool half_tensor, bool scaled_tanh = true) {
  Plan plan;
  if (limit > 0.0f) {
    plan.limit = limit;
    plan.clip_max = 20.0f * limit;
    plan.inv_limit = 1.0f / limit;
  }
  plan.scaled_tanh = scaled_tanh;
  // Without a limit the square has no bound; with one it is limit^2.
  plan.saturate = half_tensor && (!(limit > 0.0f) || limit * limit > 65500.0f);
  return plan;
}

// The activation as the composite defines it, before any saturation.
inline double Reference(double x, double limit) {
  double y = x;
  if (limit > 0.0) {
    y = std::tanh(std::min(std::max(x / limit, -20.0), 20.0)) * limit;
  }
  y = std::max(y, 0.0);
  return y * y;
}

// What the layers of `plan` compute for `x`, in FP32.
inline float EvalPlan(const Plan& plan, float x) {
  float y;
  if (plan.limit > 0.0f) {
    const float clipped = std::max(0.0f, std::min(plan.clip_max, x));
    y = plan.scaled_tanh ? plan.limit * std::tanh(plan.inv_limit * clipped)
                         : std::tanh(clipped * plan.inv_limit) * plan.limit;
  } else {
    y = std::max(x, 0.0f);
  }
  float out = y * y;
  if (plan.saturate) out = std::max(0.0f, std::min(65500.0f, out));
  return out;
}

namespace internal {

// A constant of one value that broadcasts against `like`, of its type. The
// weights point at `value`.
inline nvinfer1::ITensor* Scalar(nvinfer1::INetworkDefinition& network,
                                 nvinfer1::ITensor& like, const float* value) {
  nvinfer1::Dims dims{};
  dims.nbDims = like.getDimensions().nbDims;
  for (int i = 0; i < dims.nbDims; ++i) dims.d[i] = 1;
  nvinfer1::IConstantLayer* constant = network.addConstant(
      dims, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, value, 1});
  if (constant == nullptr) return nullptr;
  nvinfer1::ITensor* tensor = constant->getOutput(0);
  if (tensor == nullptr || like.getType() == nvinfer1::DataType::kFLOAT) {
    return tensor;
  }
  nvinfer1::ICastLayer* cast = network.addCast(*tensor, like.getType());
  return cast == nullptr ? nullptr : cast->getOutput(0);
}

inline nvinfer1::ITensor* Clip(nvinfer1::INetworkDefinition& network,
                               nvinfer1::ITensor& x, float low, float high) {
  nvinfer1::IActivationLayer* clip =
      network.addActivation(x, nvinfer1::ActivationType::kCLIP);
  if (clip == nullptr) return nullptr;
  clip->setAlpha(low);
  clip->setBeta(high);
  return clip->getOutput(0);
}

inline nvinfer1::ITensor* Product(nvinfer1::INetworkDefinition& network,
                                  nvinfer1::ITensor* a, nvinfer1::ITensor* b) {
  if (a == nullptr || b == nullptr) return nullptr;
  nvinfer1::IElementWiseLayer* product =
      network.addElementWise(*a, *b, nvinfer1::ElementWiseOperation::kPROD);
  return product == nullptr ? nullptr : product->getOutput(0);
}

// The layers of `plan` after `x`, in x's type.
inline nvinfer1::ITensor* AddTypedLayers(nvinfer1::INetworkDefinition& network,
                                         nvinfer1::ITensor& x,
                                         const Plan& plan) {
  nvinfer1::ITensor* y = nullptr;
  if (plan.limit > 0.0f) {
    nvinfer1::ITensor* clipped =
        internal::Clip(network, x, 0.0f, plan.clip_max);
    if (clipped == nullptr) return nullptr;
    if (plan.scaled_tanh) {
      nvinfer1::IActivationLayer* tanh = network.addActivation(
          *clipped, nvinfer1::ActivationType::kSCALED_TANH);
      if (tanh == nullptr) return nullptr;
      tanh->setAlpha(plan.limit);
      tanh->setBeta(plan.inv_limit);
      y = tanh->getOutput(0);
    } else {
      nvinfer1::ITensor* scaled = internal::Product(
          network, clipped, internal::Scalar(network, x, &plan.inv_limit));
      if (scaled == nullptr) return nullptr;
      nvinfer1::IActivationLayer* tanh =
          network.addActivation(*scaled, nvinfer1::ActivationType::kTANH);
      if (tanh == nullptr) return nullptr;
      y = internal::Product(network, tanh->getOutput(0),
                            internal::Scalar(network, x, &plan.limit));
    }
  } else {
    nvinfer1::IActivationLayer* relu =
        network.addActivation(x, nvinfer1::ActivationType::kRELU);
    if (relu == nullptr) return nullptr;
    y = relu->getOutput(0);
  }
  nvinfer1::ITensor* out = internal::Product(network, y, y);
  if (out == nullptr || !plan.saturate) return out;
  return internal::Clip(network, *out, 0.0f, 65500.0f);
}

}  // namespace internal

// Adds the layers of `plan` after `x` and returns their output, of x's shape
// and type; null when the network refuses a layer. The constants of the
// decomposed tanh point into `plan`: it must outlive the network's build.
inline nvinfer1::ITensor* AddLayers(nvinfer1::INetworkDefinition& network,
                                    nvinfer1::ITensor& x, const Plan& plan) {
  const nvinfer1::DataType type = x.getType();
  if (!plan.widen || type == nvinfer1::DataType::kFLOAT) {
    return internal::AddTypedLayers(network, x, plan);
  }
  nvinfer1::ICastLayer* wide = network.addCast(x, nvinfer1::DataType::kFLOAT);
  if (wide == nullptr || wide->getOutput(0) == nullptr) return nullptr;
  nvinfer1::ITensor* out =
      internal::AddTypedLayers(network, *wide->getOutput(0), plan);
  if (out == nullptr) return nullptr;
  nvinfer1::ICastLayer* narrow = network.addCast(*out, type);
  return narrow == nullptr ? nullptr : narrow->getOutput(0);
}

}  // namespace litert::nvidia::clamped_relu_square

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_CLAMPED_RELU_SQUARE_H_
