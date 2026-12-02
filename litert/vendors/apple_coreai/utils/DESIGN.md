# utils: design

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

This directory holds the production C++ reader of LCAI containers. It
validates a container in memory and writes the `.aimodel` bundle it carries to
the local filesystem, where CoreAI can load it.

## Where it fits

```mermaid
flowchart LR
  bytes["DISPATCH_OP bytecode span"] --> parse["ParseLcaiContainer"]
  parse --> create["ExtractedAiModel::Create"]
  create --> dir["parent/litert_coreai_XXXXXX/main.aimodel/"]
  dir --> dispatch["dispatch/ CoreAiModelLoad"]
  parse --> builder["tools/ BuildDispatchModelFromLcai"]
```

`dispatch/` extracts each distinct bytecode range once and keeps the result
alive while the model is loaded. `tools/` uses the parser to build dispatch
models. The format is defined in [schema](../schema/README.md).

## Layout

| File | Role |
|---|---|
| `lcai_extraction_util.h` | Public API: format constants and limits, parsed types, parse and extract functions. |
| `lcai_extraction_util.cc` | Validation, file creation with POSIX calls, cleanup, kept-extraction cache. |
| `lcai_extraction_util_test.cc` | Parser, extractor and `ExtractedAiModel` tests. |
| `BUILD` | The library and its test; neither supports Windows. |

## Key concepts and data flow

- **Parsing.** `ParseLcaiContainer` returns the packed files (offsets relative
  to the payload start) and the port contract. It copies no file contents and
  keeps no reference to the payload. Only the manifest goes through the
  FlatBuffers verifier. `ParseLcaiPayload` runs the same checks and returns
  only the files, so every reader accepts the same containers.
- **Extraction.** `ExtractLcaiPayload` writes every file below a directory
  that must not exist yet, and removes everything it created on failure.
- **Owned extraction.** `ExtractedAiModel::Create` validates, then extracts
  into a fresh `<parent>/litert_coreai_XXXXXX/main.aimodel` (`mkdtemp(3)`). An
  empty parent means the system temp directory, which honors `TMPDIR`; a
  relative one is made absolute so paths survive a working-directory change.
  The object owns the directory, removes it on destruction, and exposes the
  bundle path and the port contract.
  A compiled bundle is extracted as `main.aimodelc` instead
  ([bundle directory name](../schema/README.md#bundle-directory-name)).
- **Kept extractions.** With `keep_directory = true`, the bundle goes to a
  fixed `<parent>/litert_coreai_cache_<digest>/<bundle directory>`, named
  by the SHA-256 of the payload. It is reused only if trusted: owned by the
  effective user, without group or other access, and holding every packed
  file at its size. Otherwise the bundle is extracted to a temporary directory
  and renamed into place, or, if an untrusted entry holds the name, used
  privately (`keep_directory()` false). A later `keep_directory = false` call
  adopts a trusted kept directory and removes it; otherwise it survives
  destruction. The dispatch runtime sets it from `keep_model_cache`; apps own
  cleanup ([options header](../../../c/options/litert_apple_coreai_options.h)).

## Design decisions and invariants

- **No filesystem side effects for bad input.** All validation happens before
  the first directory is created, so a malformed container leaves nothing
  behind. Errors:

  | Status | Cause |
  |---|---|
  | `kLiteRtStatusErrorInvalidArgument` | Structural problem or empty payload. |
  | `kLiteRtStatusErrorIncompatibleByteCodeVersion` | Version other than 1. |
  | `kLiteRtStatusErrorAlreadyExists` | Extraction target already exists. |
  | `kLiteRtStatusErrorFileIO` | Other filesystem failures. |

- **Defensive extraction.** Directories get mode `0700` and files `0600`,
  opened with `O_EXCL | O_NOFOLLOW`, so an existing entry or a planted symlink
  causes a failure instead of being followed. Paths are validated so that none
  can escape the bundle (`..`, absolute paths, NUL, backslash) or collide with
  another (duplicates, a file that is also a directory prefix).
- **Bounded work.** An extraction creates at most 65536 files. Function and
  port tables are capped at 4096 entries each, and names and path components
  at 255 bytes (`NAME_MAX`).
- **Alignment is checked, not repaired.** A payload whose base address is not
  8-byte aligned is rejected.
- **Scratch space by default, not a cache.** Every load writes a full copy of
  the bundle and removes it afterwards. Directories left by a killed process
  keep the `litert_coreai_` prefix. Nothing here deletes them, because such a
  directory may belong to another live process.
- **Thread safety.** Concurrent calls on distinct arguments do not interfere.
  `ExtractedAiModel` is move-only; a moved-from object owns nothing. An
  instance must not be destroyed while another thread uses its paths. Removal
  failures in the destructor are logged, not reported.
- **POSIX only.** The code relies on `open(2)`, `mkdir(2)` and `mkdtemp(3)`.

## Extending

- New manifest fields: add validation next to `ParseFunctions`, expose the
  result in `LcaiContainer` (and `ExtractedAiModel` if the dispatch runtime
  needs it), and add a limit constant if the field is a list. Keep the rules
  identical to the Python reader in `tools/lcai_writer.py`.
- Every new rejection rule needs a test here and a matching case in
  `tools/lcai_writer_test.py`.

## Testing

```shell
bazel test //litert/vendors/apple_coreai/utils:lcai_extraction_util_test
```

The test builds containers in memory and covers parsing and every rejection,
extraction and cleanup, and `ExtractedAiModel` ownership, moves and kept
directories. It runs on Linux and macOS.

## Related

- [LCAI format](../schema/README.md), [schema design](../schema/DESIGN.md)
- [dispatch design](../dispatch/DESIGN.md), [tools design](../tools/DESIGN.md),
  [Apple CoreAI vendor design](../DESIGN.md)
