# build_defs: design

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

This directory holds `macos_py.bzl`, Bazel macros that the Apple CoreAI Python
tests and binaries use instead of the plain Python rules, so the same target
builds and runs on both Linux and macOS.

## Where it fits

The Python code in this tree depends on NumPy and other C extension modules,
and some build configurations cannot build those for macOS out of the box. The
macros hide that from `BUILD` files: a target written once with, say,
`coreai_pytype_strict_contrib_test` works on both platforms.

```mermaid
flowchart LR
  build["tools/BUILD"] --> macro["coreai_* macro"]
  macro --> inner["inner py rule (hidden)"]
  macro --> wrapper["wrapper rule (public name)"]
  wrapper --> inner
```

## Layout

| File | Role |
|---|---|
| `macos_py.bzl` | The four `coreai_*` macros and the private rules behind them. |
| `BUILD` | Package for the macros; may define `:export_python_c_api` (see below). |

## Key concepts and data flow

`coreai_py_test`, `coreai_py_binary`, `coreai_pytype_strict_contrib_test` and
`coreai_pytype_strict_binary` are drop-in replacements for the rule each name
ends with. `main` defaults to the first source.

In builds that do not need the macOS workaround, including the open-source
build, a macro just calls the base rule. Otherwise it creates two targets:

1. A private inner target, `_<name>_macos_inner`, of the base rule. It is
   tagged `manual` (and similar) so wildcard patterns skip it, and it depends
   on `:export_python_c_api`.
2. A wrapper with the public name. It symlinks the inner executable, merges its
   runfiles, and forwards `testonly`, compatibility and test attributes, the run
   environment and execution info.

On other platforms the wrapper only forwards. On macOS it also:

- applies a configuration transition that adds per-file compiler flags so
  NumPy, `ml_dtypes` and the Python runtime compile on Darwin (NumPy's
  generated configuration assumes glibc);
- links the Python executable with `-Wl,-exported_symbol,*` (via
  `:export_python_c_api`), so extension modules can find Python C API symbols
  the executable does not use itself;
- links each `py_extension` in `deps` into an `<module>.abi3.so` with
  `-undefined dynamic_lookup` and adds these, plus the prebuilt macOS `psutil`
  extension, to the runfiles.

Test wrappers are also tagged `nomsan`, because the CoreAI Python package loads
prebuilt, uninstrumented C++ libraries that cause false MemorySanitizer
reports.

## Design decisions and invariants

- **The exported-symbol flag must reach only the executable.** Combined with
  `-undefined dynamic_lookup`, as in the `.abi3.so` links, it would turn
  undefined symbols into flat-namespace re-exports, which dyld rejects when it
  coalesces weak definitions of a library loaded later. That is why only the
  inner executable depends on `:export_python_c_api`.
- **Transition, not global flags.** The extra compiler flags apply only to the
  wrapped targets. The cost is that the package must be allowed to use
  function transitions, which limits where the macros can be used.
- **Temporary.** Once NumPy, `ml_dtypes` and `py_extension` build on macOS
  directly, the macros can become plain forwards.

## Extending

- To wrap another Python rule, add a macro that calls `_wrap_py_executable`
  with the base rule and the test or binary wrapper rule, and add the matching
  no-op branch to the open-source replacement block.
- To forward another attribute, add it to `_SHARED_ATTRS` or `_TEST_ATTRS`.
- Another extension that needs Darwin flags gets an entry in
  `_DARWIN_PER_FILE_COPTS`.

## Testing

There is no dedicated test. Every target that uses the macros exercises them,
for example:

```shell
bazel test //litert/vendors/apple_coreai/tools:lcai_writer_test \
  //litert/vendors/apple_coreai/tools:aimodel_manifest_test \
  //litert/vendors/apple_coreai/tools:aimodel_to_tflite_test
```

Running the same targets on a Mac checks the macOS path.

## Related

- [tools design](../tools/DESIGN.md), [Apple CoreAI vendor design](../DESIGN.md)
