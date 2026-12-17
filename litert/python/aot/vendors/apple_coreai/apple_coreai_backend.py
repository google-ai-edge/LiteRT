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

"""Backend implementation for the Apple CoreAI AOT compiler plugin.

The backend is opt-in: unlike the vendors imported by `aot/vendors`, it is
registered with `import_vendor` (and its in-process plugin with
`apply_plugin`) only once this module is imported. Callers import
`apple_coreai.apple_coreai_backend` (and depend on its BUILD target) before
calling `aot_compile` with an Apple `target.Target`.

Without that import, `aot_compile` rejects an Apple target with "Unsupported
backend id: apple_coreai", and compiling for all registered targets skips
Apple. The backend stays out of `aot/vendors` so that it stays opt-in: it
depends on the CoreAI SDK's prebuilt native libraries.
"""

from collections.abc import Iterable, Mapping, Sequence
import copy
import dataclasses
import functools
import pathlib
import sys
import tempfile
from typing import Any

from litert.python.aot.core import aot_types
from litert.python.aot.core import apply_plugin
from litert.python.aot.core import components
from litert.python.aot.vendors import import_vendor
from litert.python.aot.vendors.apple_coreai import target as target_lib
from litert.python.aot.vendors.apple_coreai.core import options as options_lib

FLAG_PREFIX = "apple_coreai_"
"""Prefix for Apple CoreAI compiler flags in `Backend.config`."""

OPTIONS_FLAG = "apple_coreai_options"
"""Optional config key holding a `CompilerOptions` or options mapping."""


def _options_flag_values(mapping: Mapping[str, Any]) -> dict[str, Any]:
  """The option values of `mapping[OPTIONS_FLAG]`, or `{}` when it is absent."""
  raw_options = mapping.get(OPTIONS_FLAG)
  if raw_options is None:
    return {}
  if isinstance(raw_options, options_lib.CompilerOptions):
    return {
        field.name: getattr(raw_options, field.name)
        for field in dataclasses.fields(options_lib.CompilerOptions)
    }
  if isinstance(raw_options, Mapping):
    return dict(raw_options)
  raise TypeError(
      f"{OPTIONS_FLAG} must be a CompilerOptions or Mapping, got"
      f" {type(raw_options).__name__}."
  )


def _explicit_flag_values(mapping: Mapping[str, Any]) -> dict[str, Any]:
  """The `apple_coreai_<option>` entries of `mapping`, without the prefix."""
  return {
      key.removeprefix(FLAG_PREFIX): value
      for key, value in mapping.items()
      if key != OPTIONS_FLAG and key.startswith(FLAG_PREFIX)
  }


def _merged_flag_values(config: Mapping[str, Any]) -> dict[str, Any]:
  """Merges the Apple CoreAI options of `config` and its `compilation_config`.

  `apple_coreai_options` (a `CompilerOptions`, whose every field counts, or a
  mapping) provides the base values; explicit `apple_coreai_<option>` entries
  override them, so a default field of a `CompilerOptions` never masks an
  explicit flag. At each of the two levels, `compilation_config` takes
  precedence over `config`.

  Args:
    config: Backend configuration dictionary or plugin keyword arguments.

  Returns:
    The option values by option name (without the prefix).

  Raises:
    TypeError: If `compilation_config` or `apple_coreai_options` has an invalid
      type.
  """
  compilation_config = config.get("compilation_config")
  if compilation_config is not None and not isinstance(
      compilation_config, Mapping
  ):
    raise TypeError(
        "compilation_config must be a Mapping, got"
        f" {type(compilation_config).__name__}."
    )
  mappings: list[Mapping[str, Any]] = [config]
  if compilation_config is not None:
    mappings.append(compilation_config)
  merged: dict[str, Any] = {}
  for mapping in mappings:
    merged.update(_options_flag_values(mapping))
  for mapping in mappings:
    merged.update(_explicit_flag_values(mapping))
  return merged


def extract_compiler_options(
    config: Mapping[str, Any],
) -> options_lib.CompilerOptions:
  """Parses and validates `CompilerOptions` from a backend or plugin config.

  Reads `apple_coreai_<option>` entries and an optional `apple_coreai_options`
  (a `CompilerOptions` or mapping of base values) from both `config` and
  `config.get("compilation_config", {})`. Explicit `apple_coreai_<option>`
  entries override `apple_coreai_options`, and `compilation_config` takes
  precedence over `config`. Keys that do not start with `apple_coreai_` (such
  as framework keys or other vendors' flags) are ignored.

  Args:
    config: Backend configuration dictionary or plugin keyword arguments.

  Returns:
    A validated `CompilerOptions` instance.

  Raises:
    TypeError: If `compilation_config` or `apple_coreai_options` has an invalid
      type.
    ValueError: If any `apple_coreai_<option>` key is unknown or has an invalid
      value.
  """
  return options_lib.CompilerOptions.from_mapping(_merged_flag_values(config))


def extract_plugin_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
  """The merged options of `config` as `apple_coreai_<option>` plugin kwargs.

  See `extract_compiler_options` for the merge rules.

  Raises:
    TypeError: If `compilation_config` or `apple_coreai_options` has an invalid
      type.
  """
  return {
      f"{FLAG_PREFIX}{key}": value
      for key, value in _merged_flag_values(config).items()
  }


_MISSING_COREAI_SDK_MESSAGE = (
    "Compiling for Apple CoreAI needs Apple's coreai-core Python SDK (Python"
    " 3.11+ on macOS arm64 or Linux x86_64). Install it with: pip install"
    " 'ai-edge-litert[npu-apple-coreai]'"
)


def apple_coreai_python_plugin(
    input_model: aot_types.Model,
    output_model: aot_types.Model,
    soc_model: str,
    *,
    subgraphs_to_compile: Sequence[int] | None = None,
    **kwargs: Any,
) -> aot_types.PartitionStats:
  """In-process Python compiler plugin for Apple CoreAI.

  Registered with `apply_plugin.register_python_plugin` under
  `SocManufacturer.APPLE` (`"Apple"`). Compiles `input_model` in-process via
  `compiler.compile_model` on `litert_model`, writes the serialized dispatch
  model to `output_model`, and returns the per-subgraph `PartitionStats`.

  Args:
    input_model: Input LiteRT model (file-backed or in-memory).
    output_model: Output LiteRT model destination (file-backed or in-memory).
    soc_model: Target SoC model (e.g. `"APPLE_SILICON"` or `"h18p"`).
    subgraphs_to_compile: Optional sequence of subgraph indices to compile.
    **kwargs: Extra keyword arguments forwarded by `ApplyPlugin` (supports
      `apple_coreai_<option>` flags and `apple_coreai_options`).

  Returns:
    The `PartitionStats` from the compilation report.

  Raises:
    ValueError: If `soc_model` or any compiler option is invalid, or if the
      model cannot be compiled by the Apple CoreAI backend.
  """
  soc = target_lib.SocModel(soc_model)
  portable = soc in (target_lib.SocModel.ALL, target_lib.SocModel.APPLE_SILICON)
  options = extract_compiler_options(kwargs)

  # Import the compiler lazily so importing `apple_coreai_backend` does not load
  # the native CoreAI SDK until compilation actually runs.
  # pylint: disable=g-import-not-at-top
  try:
    from litert.python.aot.vendors.apple_coreai.core import compiler
    from litert.python.aot.vendors.apple_coreai.core import fused_activation
    from litert.python.aot.vendors.apple_coreai.core import lowering
    from litert.python.aot.vendors.apple_coreai.core import quantization
    from litert.python.litert_model import litert_model as ir
    from litert.vendors.apple_coreai.tools import aimodel_device_compiler
  except ModuleNotFoundError as e:
    if e.name != "coreai" and not (e.name or "").startswith("coreai."):
      raise
    raise ModuleNotFoundError(_MISSING_COREAI_SDK_MESSAGE, name=e.name) from e
  # pylint: enable=g-import-not-at-top

  source: bytes | pathlib.Path = (
      input_model.model_bytes if input_model.in_memory else input_model.path
  )
  with tempfile.TemporaryDirectory(prefix="litert_apple_coreai_") as tmp_dir:
    # Models the compiler does not support are user errors (`ValueError`, which
    # `aot_compile(keep_going=True)` records per backend); internal and SDK
    # errors propagate unchanged.
    try:
      result = compiler.compile_model(
          source,
          options=options,
          work_dir=pathlib.Path(tmp_dir),
          subgraph_indices=subgraphs_to_compile,
          soc_model=None if portable else soc.value,
      )
    except (
        aimodel_device_compiler.DeviceCompilationError,
        ir.ShapeInferenceError,
        lowering.UnsupportedOpError,
        lowering.UnsupportedConfigurationError,
        quantization.UnsupportedQuantizationError,
        fused_activation.UnsupportedActivationError,
    ) as error:
      raise ValueError(str(error)) from error

  if output_model.in_memory:
    output_model.set_bytes(result.model_bytes)
  else:
    output_model.path.parent.mkdir(parents=True, exist_ok=True)
    output_model.path.write_bytes(result.model_bytes)

  return result.report.partition_stats()


apply_plugin.register_python_plugin(
    target_lib.SocManufacturer.APPLE,
    apple_coreai_python_plugin,
)


@import_vendor.register_backend
class AppleCoreAiBackend(aot_types.Backend):
  """Backend implementation for the Apple CoreAI compiler plugin."""

  def __init__(self, config: aot_types.Config):
    """Initializes the Apple CoreAI backend and validates its configuration."""
    super().__init__(config)
    # In hermetic Python binaries `sys.executable` is None, and tqdm (used by
    # the AOT framework's progress bars) fails when it lazily creates its
    # multiprocessing lock, which needs an interpreter path. Presetting
    # `TqdmDefaultWriteLock.mp_lock` to None makes tqdm use only its thread
    # lock.
    if sys.executable is None and "tqdm.std" in sys.modules:
      tqdm_lock = getattr(sys.modules["tqdm.std"], "TqdmDefaultWriteLock", None)
      if tqdm_lock is not None and not hasattr(tqdm_lock, "mp_lock"):
        tqdm_lock.mp_lock = None
    self._soc_model = target_lib.SocModel(self.config.get("soc_model", "ALL"))
    self._compiler_options = extract_compiler_options(self.config)

  @classmethod
  def id(cls) -> str:
    """See base class."""
    return target_lib.Target.backend_id()

  @classmethod
  def create(cls, config: aot_types.Config) -> "AppleCoreAiBackend":
    """Creates an `AppleCoreAiBackend` from `config`."""
    if config.get("backend_id", "") != cls.id():
      raise ValueError("Invalid backend id")
    return cls(config)

  @property
  def soc_manufacturer(self) -> target_lib.SocManufacturer:
    """Returns the Apple SoC manufacturer."""
    return target_lib.SocManufacturer.APPLE

  @property
  def soc_model(self) -> target_lib.SocModel:
    """Returns the configured Apple SoC model."""
    return self._soc_model

  @property
  def compiler_options(self) -> options_lib.CompilerOptions:
    """Returns the validated `CompilerOptions` for this backend instance."""
    return self._compiler_options

  @property
  def target(self) -> target_lib.Target:
    """See base class."""
    return target_lib.Target(self.soc_model, self.soc_manufacturer)

  @property
  def target_id(self) -> str:
    """See base class."""
    return repr(self.target)

  def specialize(self) -> Iterable["AppleCoreAiBackend"]:
    """Specializes `SocModel.ALL` into the portable `APPLE_SILICON` target."""
    # Device SoCs are compiled for only when a `Target` names them.
    if self.soc_model != target_lib.SocModel.ALL:
      yield self
    else:
      new_config = copy.deepcopy(self.config)
      new_config["backend_id"] = self.id()
      new_config["soc_model"] = target_lib.SocModel.APPLE_SILICON.value
      yield self.create(new_config)

  def call_component(
      self,
      input_model: aot_types.Model,
      output_model: aot_types.Model,
      component: aot_types.Component,
  ) -> Any:
    """See base class."""
    return _call_component(component, self, input_model, output_model)


@functools.singledispatch
def _call_component(
    component: aot_types.Component,
    backend: AppleCoreAiBackend,
    unused_input_model: aot_types.Model,
    unused_output_model: aot_types.Model,
) -> Any:
  raise NotImplementedError(
      f"{backend.id()} backend does not support"
      f" {component.component_name} component."
  )


@_call_component.register
def _apply_plugin(
    component: components.ApplyPluginT,
    backend: AppleCoreAiBackend,
    input_model: aot_types.Model,
    output_model: aot_types.Model,
) -> Any:
  extra_kwargs = extract_plugin_kwargs(backend.config)
  return component(
      input_model,
      output_model,
      backend.soc_manufacturer,
      backend.soc_model,
      **extra_kwargs,
  )


@_call_component.register
def _mlir_transforms(
    component: components.MlirTransformsT,
    unused_backend: AppleCoreAiBackend,
    input_model: aot_types.Model,
    output_model: aot_types.Model,
) -> Any:
  return component(
      input_model,
      output_model,
      [],
  )
