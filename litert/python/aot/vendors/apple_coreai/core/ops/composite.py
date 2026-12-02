# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Translators for `STABLEHLO_COMPOSITE` operators (`odml.rms_norm`)."""

from collections.abc import Callable, Mapping, Sequence
import math

import numpy as np

from litert.python.aot.vendors.apple_coreai.core import coreai_adapter
from litert.python.aot.vendors.apple_coreai.core import registry
from litert.python.aot.vendors.apple_coreai.core.ops import common
from litert.python.litert_model import litert_model as ir

ca = coreai_adapter.ca
LayoutClass = registry.LayoutClass
LoweringContext = common.LoweringContext
OpRegistration = registry.OpRegistration
UnsupportedConfigurationError = common.UnsupportedConfigurationError
Value = coreai_adapter.Value

RMS_NORM_OP = "STABLEHLO_COMPOSITE:odml.rms_norm"
"""Registry key for the `odml.rms_norm` StableHLO composite operator."""

RMS_NORM_COMPOSITE = "rms_norm"
"""Name of the CoreAI composite `odml.rms_norm` emits under `composite`."""

RMS_NORM_INPUT_NAMES = ("input", "scale")
"""Port names of the CoreAI `rms_norm` composite declaration."""

DEFAULT_RMS_NORM_EPS = 1e-6
"""Default epsilon when `odml.rms_norm` omits `epsilon` in attributes."""


def _rms_norm_epsilon(op: ir.Op) -> float:
  """Extracts and validates the `epsilon` attribute of an `odml.rms_norm` op."""
  attrs = registry.composite_attributes(op)
  unknown = set(attrs) - {"epsilon"}
  if unknown:
    raise UnsupportedConfigurationError(
        f"{RMS_NORM_OP}: unsupported composite attributes {sorted(unknown)}."
    )
  raw_eps = attrs.get("epsilon", DEFAULT_RMS_NORM_EPS)
  if isinstance(raw_eps, bool):
    raise ValueError(
        f"{RMS_NORM_OP}: epsilon must be a number, got {raw_eps!r}."
    )
  eps = float(raw_eps)
  if not math.isfinite(eps) or eps <= 0.0:
    raise ValueError(
        f"{RMS_NORM_OP}: epsilon must be finite and positive, got {eps!r}."
    )
  return eps


def _rms_norm_body(eps: float) -> Callable[[Sequence[Value]], Value]:
  """Builds the body of the CoreAI `rms_norm` composite (or inline primitive)."""

  def body(arguments: Sequence[Value]) -> Value:
    x, scale = arguments
    in_dtype = coreai_adapter.dtype_of(x)
    rank = len(coreai_adapter.shape_of(x))
    compute_x = ca.cast(x, ca.float32) if in_dtype != ca.float32 else x
    sq = ca.broadcasting_mul(compute_x, compute_x)
    mean_sq = ca.reduce_mean(sq, common.int32_vector([rank - 1]))
    eps_const = coreai_adapter.constant(np.float32(eps))
    inv_rms = ca.rsqrt(ca.broadcasting_add(mean_sq, eps_const))
    normalized = ca.broadcasting_mul(compute_x, inv_rms)
    if in_dtype != ca.float32:
      normalized = ca.cast(normalized, in_dtype)
    return ca.broadcasting_mul(normalized, scale)

  return body


def translate_rms_norm(ctx: LoweringContext, op: ir.Op) -> Value:
  """STABLEHLO_COMPOSITE:odml.rms_norm over the last axis."""
  choice = ctx.options.lowering(RMS_NORM_OP)
  if choice == "decomposition":
    raise UnsupportedConfigurationError(
        f"{RMS_NORM_OP}: lowering='decomposition' requires"
        " transforms.composites.composite_pass to run before lowering, and the"
        " composite to reference a valid decomposition subgraph."
    )
  x, scale = common.check_inputs(ctx, op, 2)
  out = common.single_output(ctx, op)
  common.require_same_type(RMS_NORM_OP, [x, scale, out])
  if not common.is_floating(out):
    raise UnsupportedConfigurationError(
        f"{RMS_NORM_OP} on {common.type_name(out)} tensors is not supported;"
        " it computes in FLOAT32 or FLOAT16."
    )
  x_shape = common.shape(x)
  if not x_shape:
    raise ValueError(f"{RMS_NORM_OP} needs an input of rank one or more.")
  if common.shape(out) != x_shape:
    raise ValueError(
        f"{RMS_NORM_OP}: output shape {list(common.shape(out))} must match"
        f" input shape {list(x_shape)}."
    )
  scale_shape = common.shape(scale)
  if (
      not scale_shape
      or len(scale_shape) > len(x_shape)
      or scale_shape[-1] != x_shape[-1]
      or any(dim != 1 for dim in scale_shape[:-1])
  ):
    raise ValueError(
        f"{RMS_NORM_OP}: scale shape {list(scale_shape)} must have last"
        f" dimension {x_shape[-1]} and unit leading dimensions (rank <="
        f" {len(x_shape)})."
    )
  eps = _rms_norm_epsilon(op)
  operands = [ctx.value(x), ctx.value(scale)]
  body = _rms_norm_body(eps)
  if choice == "composite":
    (result,) = ctx.composite(
        RMS_NORM_COMPOSITE,
        operands,
        body,
        attributes={"axes": -1, "eps": eps},
        input_names=RMS_NORM_INPUT_NAMES,
    )
    return result
  return body(operands)


REGISTRATIONS: Mapping[str, OpRegistration] = {
    RMS_NORM_OP: common.register(
        translate_rms_norm, layout_class=LayoutClass.OPAQUE
    ),
}
