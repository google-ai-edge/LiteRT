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

// Members of TensorRtGraphBuilder (compiler/tensorrt_graph_builder.cc), which
// includes this file inside the class: the lowering of the
// odml.rotated_linear composite (rotated_linear_op.h) to TensorRT layers and
// the builder's weight-only products.

private:
// Lowers an odml.rotated_linear composite that RotatedLinearRejectReason
// accepted. None is accepted yet.
Expected<void> LowerCompositeRotatedLinear(const Op& /*op*/) {
  return Error(kLiteRtStatusErrorUnsupported,
               "The odml.rotated_linear composite has no lowering yet");
}

// Logs, once per partition that lowered such a composite, how many of each
// form it lowered.
void LogRotatedLinearSummary() const {}
