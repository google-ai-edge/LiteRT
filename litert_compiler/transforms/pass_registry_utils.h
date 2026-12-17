/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_PASS_REGISTRY_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_PASS_REGISTRY_UTILS_H_

#include <memory>

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "litert_compiler/transforms/pass_options.h"
#include "litert_compiler/transforms/pipeline.h"

namespace mlir {
namespace litert_compiler::tfl {

////////////////////////////////////////////////////////////////////////////////
// Pass, Pipeline and Options Creation Utilities
////////////////////////////////////////////////////////////////////////////////

template <typename PassType>
std::unique_ptr<mlir::Pass> Create() {
  if constexpr (std::is_base_of_v<Pipeline<PassType, EmptyPassOptions>,
                                  PassType>) {
    return std::make_unique<PipelinePass<PassType>>();
  } else {
    return std::make_unique<PassType>();
  }
}

template <typename PassType, typename PassOptionsType>
std::unique_ptr<mlir::Pass> Create() {
  if constexpr (std::is_base_of_v<Pipeline<PassType, PassOptionsType>,
                                  PassType>) {
    return std::make_unique<PipelinePass<PassType, PassOptionsType>>();
  } else {
    return std::make_unique<PassType>(PassOptionsType());
  }
}

template <typename PassType>
std::unique_ptr<mlir::Pass> Create(const mlir::detail::PassOptions& options) {
  return std::make_unique<PassType>(options);
}

////////////////////////////////////////////////////////////////////////////////
// Registration Utilities
////////////////////////////////////////////////////////////////////////////////

// Utility to register a pass without options.
template <typename PassType>
void Register() {
  PassRegistration<PassType> pass([] { return Create<PassType>(); });
}

// Utility to register a pass with options.
template <typename PassType, typename PassOptionsType>
void Register() {
  auto pass_argument = PassType::GetArgument();
  auto pass_description = PassType::GetDescription();

  if constexpr (std::is_base_of_v<Pipeline<PassType, PassOptionsType>,
                                  PassType>) {
    // PassType is derived from PipelinePass, proceed with registration
    // of the pipeline.
    PassPipelineRegistration<PassOptionsType>(
        pass_argument, pass_description,
        [](OpPassManager& pm, const PassOptionsType& options) {
          auto pipeline = PassType();
          pipeline.AddPasses();
          pipeline.GetPipeline(pm, options);
        });
  } else {
    PassPipelineRegistration<PassOptionsType>(
        pass_argument, pass_description,
        [](OpPassManager& pm, const PassOptionsType& options) {
          pm.addPass(std::move(Create<PassType>(options)));
        });
  }
}

}  // namespace litert_compiler::tfl
}  // namespace mlir

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_TRANSFORMS_PASS_REGISTRY_UTILS_H_
