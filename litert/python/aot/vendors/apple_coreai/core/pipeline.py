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

"""The IR transform pipeline that runs between shape inference and lowering.

A transform is an in-place LiteRT IR pass (`transforms/precision.py`,
`transforms/layout.py`, ...) that rewrites a model into the
"CoreAI-lowering-ready" form `lowering.lower_subgraph` expects. The compiler,
the test harness and the passes themselves share the `Transform` signature
and `run_transforms` from here, avoiding an import cycle between the passes
and the compiler.
"""

from collections.abc import Callable, Sequence

from litert.python.aot.vendors.apple_coreai.core import options as options_lib
from litert.python.aot.vendors.apple_coreai.core import registry as registry_lib
from litert.python.litert_model import litert_model as ir

Transform = Callable[
    [ir.Model, options_lib.CompilerOptions, registry_lib.OpRegistry], None
]
"""An in-place IR pass: `transform(model, options, registry)`.

Transforms run after `ir.Model.infer_shapes` (their output may no longer be
valid TFLite IR, e.g. NCHW spatial operators, so shapes are never re-inferred
afterwards) and before lowering. They may consult the registry's traits
(`registry.OpRegistration.layout_class`, `parameter_inputs`, ...).
"""


def run_transforms(
    model: ir.Model,
    options: options_lib.CompilerOptions,
    registry: registry_lib.OpRegistry,
    transforms: Sequence[Transform],
) -> None:
  """Runs `transforms` over `model` in order.

  Args:
    model: The model, modified in place.
    options: Compiler options, passed to every transform.
    registry: Operator registrations, passed to every transform.
    transforms: The passes, in execution order.
  """
  for transform in transforms:
    transform(model, options, registry)
