
// Copyright 2024 Google LLC.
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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_GENERATORS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_GENERATORS_H_

// clang-format off
#include "litert/test/generators/binary_no_bcast.h"  // IWYU pragma: export
#include "litert/test/generators/buffer_aliasing.h"  // IWYU pragma: export
#include "litert/test/generators/common.h"  // IWYU pragma: export
#include "litert/test/generators/conv_2d.h"  // IWYU pragma: export
#include "litert/test/generators/depthwise_conv_2d.h"  // IWYU pragma: export
#include "litert/test/generators/dequantize.h"  // IWYU pragma: export
#include "litert/test/generators/extra_model.h"  // IWYU pragma: export
#include "litert/test/generators/unary.h"  // IWYU pragma: export
#include "litert/test/generators/reduction.h"  // IWYU pragma: export
#include "litert/test/generators/pooling.h"  // IWYU pragma: export
#include "litert/test/generators/binary_broadcast.h"  // IWYU pragma: export
#include "litert/test/generators/reshape.h"  // IWYU pragma: export
#include "litert/test/generators/transformer_layer.h"  // IWYU pragma: export
#include "litert/test/generators/transpose.h"  // IWYU pragma: export
#include "litert/test/generators/batch_matmul.h"  // IWYU pragma: export
#include "litert/test/generators/fully_connected.h"  // IWYU pragma: export
#include "litert/test/generators/concatenation.h"  // IWYU pragma: export
#include "litert/test/generators/softmax.h"  // IWYU pragma: export
#include "litert/test/generators/pad.h"  // IWYU pragma: export
#include "litert/test/generators/sdpa_transposed.h"  // IWYU pragma: export
#include "litert/test/generators/cache_update_sdpa_transposed.h"  // IWYU pragma: export
#include "litert/test/generators/mean.h"  // IWYU pragma: export
#include "litert/test/generators/slice.h"  // IWYU pragma: export
#include "litert/test/generators/select_v2.h"  // IWYU pragma: export
#include "litert/test/generators/sdpa.h"  // IWYU pragma: export
#include "litert/test/generators/swiglu.h"  // IWYU pragma: export
#include "litert/test/generators/qkv_norm_rope.h"  // IWYU pragma: export
#include "litert/test/generators/comparison.h"  // IWYU pragma: export
#include "litert/test/generators/rms_norm.h"  // IWYU pragma: export
#include "litert/test/generators/rope.h"  // IWYU pragma: export
#include "litert/test/generators/group_norm.h"  // IWYU pragma: export
#include "litert/test/generators/layer_norm.h"  // IWYU pragma: export
#include "litert/test/generators/moe_experts.h"  // IWYU pragma: export
#include "litert/test/generators/tfl_moe.h"  // IWYU pragma: export
#include "litert/test/generators/runtime_bmm.h"  // IWYU pragma: export
#include "litert/test/generators/activations.h"  // IWYU pragma: export
#include "litert/test/generators/arg_min_max.h"  // IWYU pragma: export
#include "litert/test/generators/arithmetic_ops.h"  // IWYU pragma: export
#include "litert/test/generators/indexing.h"  // IWYU pragma: export
#include "litert/test/generators/logical_bitwise.h"  // IWYU pragma: export
#include "litert/test/generators/pack_split.h"  // IWYU pragma: export
#include "litert/test/generators/quantize_cast.h"  // IWYU pragma: export
#include "litert/test/generators/shape_manip.h"  // IWYU pragma: export
#include "litert/test/generators/spatial_ops.h"  // IWYU pragma: export
#include "litert/test/generators/transpose_conv.h"  // IWYU pragma: export
// clang-format on

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_GENERATORS_H_
