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

"""The default IR transform pipeline of the Apple CoreAI compiler.

`default_transforms()` is what the compiler runs between shape inference and
lowering (`pipeline.run_transforms`): composite inlining (`composite_pass`),
algebraic and structural pattern rewrites (`pattern_pass`), the precision pass
(`precision_pass`), and finally the layout pass (`layout_pass`). The order
matters:

*   inlined composites expose their operators to the pattern, precision, and
    layout passes;
*   pattern rewrites collapse multi-op expansions before precision and layout
    decisions are made;
*   the layout pass relies on quantized weights being explicitly dequantized
    (so that it can permute them at their constant) and on the precision pass
    not having to see NCHW operators.
"""

from litert.python.aot.vendors.apple_coreai.core import pipeline
from litert.python.aot.vendors.apple_coreai.core.transforms import composites
from litert.python.aot.vendors.apple_coreai.core.transforms import layout
from litert.python.aot.vendors.apple_coreai.core.transforms import patterns
from litert.python.aot.vendors.apple_coreai.core.transforms import precision

Transform = pipeline.Transform


def default_transforms() -> tuple[Transform, ...]:
  """The passes that make a model CoreAI-lowering-ready, in order."""
  return (
      composites.composite_pass,
      patterns.pattern_pass,
      precision.precision_pass,
      layout.layout_pass,
  )
