# LCAI: the LiteRT CoreAI container format

<!-- disableFinding(LINK_RELATIVE_G3DOC) -->

This directory defines the **LCAI** container, the byte format in which a
compiled Apple CoreAI `.aimodel` bundle travels inside a `.tflite` model (as the
bytecode of a LiteRT dispatch op) or as a standalone `.lcai` file.

*   [`lcai_manifest.fbs`](lcai_manifest.fbs) is the source of truth for the
    manifest schema. Never check in generated bindings; depend on the build
    targets below instead.
*   `//litert/vendors/apple_coreai/schema:lcai_manifest_schema`
    provides the C++ bindings (`lcai_manifest_generated.h`).
*   `//litert/vendors/apple_coreai/schema:lcai_manifest_schema_py`
    provides the Python bindings (module `lcai_manifest_schema_py_generated`).

The reader implementation lives in
[`lcai_extraction_util.h`](../utils/lcai_extraction_util.h); the writer is
[`lcai_writer.py`](../tools/lcai_writer.py), shared by the AOT compiler and the
[LCAI tools](../tools/README.md).

Design notes for this directory are in [DESIGN.md](DESIGN.md).

## Why a container

CoreAI compiles a model into an `.aimodel` *directory* (a bundle of several
files) and loads it from a directory path. LiteRT dispatch ops, on the other
hand, carry their vendor bytecode as one contiguous, read-only byte range that
the runtime hands to the dispatch library in memory. LCAI bridges the two: it
packs every regular file of the bundle into one byte range with a small
manifest, and the dispatch runtime restores the directory on device before
asking CoreAI to load it.

The format is deliberately minimal: no compression, no checksums, no
per-container metadata beyond what is needed to restore the files. Integrity is
the job of the enclosing `.tflite` model, and keeping file contents verbatim
keeps the reader a plain copy and leaves the door open to using them in place.

## Byte layout

All offsets below are relative to the **first byte of the container**, never to
the enclosing `.tflite` file. The container has no trailer; its length is known
from the enclosing format (for example the dispatch op's `bytecode_size`).

| Byte range             | Contents                                             |
| ---------------------- | ---------------------------------------------------- |
| `[0, 4)`               | Little-endian `uint32` size prefix `N`: the number of manifest bytes that follow the prefix. |
| `[4, 4 + N)`           | The `LcaiManifest` FlatBuffer, finished *size-prefixed* with file identifier `"LCAI"`. Consequently the ASCII bytes `L C A I` are always found at `[8, 12)`. |
| `[4 + N, data_offset)` | Zero padding that brings `data_offset` to a multiple of 8. |
| `[data_offset, end)`   | The **data region**: the raw, uncompressed contents of every file, each starting at an offset that is a multiple of 8 relative to the start of the container, with zero padding between files. |

Only the manifest is a FlatBuffer. File contents are addressed with 64-bit
offsets *outside* the FlatBuffer, so a container is not limited by the 2 GiB
FlatBuffer size limit; only the manifest itself must stay below it. Readers hand
exactly `4 + N` bytes to the FlatBuffers verifier, so the cost of validating a
container does not depend on the size of its file contents.

### Alignment

The format requires 8-byte alignment of

*   the container's base address in memory,
*   `LcaiManifest.data_offset`, and
*   every `LcaiFileEntry.offset`.

This keeps the manifest's scalar fields naturally aligned for the FlatBuffers
reader and lets file contents be used in place. A writer that embeds a container
in a `.tflite` model must therefore place it at an 8-byte-aligned offset of the
model file: TFLite `Buffer.data` is force-aligned to 16 bytes, and LiteRT's
appended-bytecode layout pads each bytecode to a writer-chosen alignment, which
must be a multiple of 8 for LCAI. The reader rejects a misaligned base address
instead of silently copying the payload.

## Manifest

```
namespace litert.apple_coreai.schema;

table LcaiFileEntry {
  path:string (required);
  offset:ulong;
  size:ulong;
}

enum LcaiElementType : int { FLOAT32 = 0, FLOAT16 = 1, INT32 = 2, UINT8 = 3,
  INT64 = 4, BOOL = 6, INT16 = 7, INT8 = 9, UINT64 = 12, UINT32 = 15,
  UINT16 = 16, INT4 = 17, INT2 = 19 }

table LcaiPort {
  name:string (required);
  shape:[long] (required);
  element_type:LcaiElementType;
}

table LcaiFunction {
  name:string (required);
  inputs:[LcaiPort] (required);
  outputs:[LcaiPort] (required);
}

table LcaiManifest {
  version:uint = 1;
  data_offset:ulong;
  files:[LcaiFileEntry] (required);
  functions:[LcaiFunction];
}

root_type LcaiManifest;   // file_identifier "LCAI"
```

Field             | Meaning
----------------- | -------
`version`         | Container format version. This document describes version **1**. Readers reject every other value (see [Versioning](#versioning)).
`data_offset`     | Offset of the data region relative to the start of the container (that is, counting the 4-byte size prefix). Must be a multiple of 8, must not be smaller than `4 + N` (it must not point inside the manifest) and must not exceed the container length. A container whose files are all empty may have `data_offset` equal to its length.
`files`           | The packed files. May be empty. The order is the writer's order (see [Paths](#paths)); readers must not rely on it beyond reproducing files.
`files[i].path`   | Relative path of the file inside the `.aimodel` bundle, see [Paths](#paths).
`files[i].offset` | Offset of the first content byte **relative to `data_offset`**. Must be a multiple of 8.
`files[i].size`   | Number of content bytes. Zero for empty files.
`functions`       | The port contract of the bundle's functions, see [Port contract](#port-contract). Optional: a container without the field declares no functions.

Every file range `[data_offset + offset, data_offset + offset + size)` must lie
inside the container, and no two ranges may overlap. An empty file has no
bytes, so it may share its `offset` with the file that follows it.

The manifest is written with `ForceDefaults` enabled: `version` is always
materialized in the buffer even though it equals the schema default, so that a
reader never has to guess which version an old writer meant.

### Paths

A `path` names a regular file below the bundle directory. It must satisfy all
of the following; readers reject containers that violate any rule:

*   It is a relative POSIX path: components are separated by a single `/` and
    the path neither starts nor ends with `/` (no empty components).
*   No component is `.` or `..`.
*   The path is valid UTF-8 and contains no NUL byte and no backslash.
*   No component is longer than 255 bytes (`NAME_MAX` on Linux and macOS).
*   Paths are unique within a container.
*   No path is a directory prefix of another path: a container must not contain
    both `a` and `a/b`.

Directories are implied by the paths of the files they contain; empty
directories cannot be represented. Symbolic links, device files and other
non-regular files are not representable either; the writer rejects bundles that
contain them.

Writers sort entries by the bytes of `path` so that identical bundles always
produce identical containers, and lay the files out in the data region in the
same order. Readers do not depend on either property.

### Bundle directory name

A container carries a portable bundle (CoreAI SDK) or one compiled for a SoC by
`coreai-build compile`, which CoreAI loads only from a `*.aimodelc` directory.
The root files decide the directory name a reader extracts to:

Root files                                                | Directory
--------------------------------------------------------- | ---------------
No `main-<soc>.mlirb`                                     | `main.aimodel`
No `main.mlirb` and exactly one `main-<soc>.mlirb`        | `main.aimodelc`
Anything else                                             | rejected

Only root paths (no `/`) count, and `<soc>` is non-empty. Writers and readers
reject the last row before writing anything; the format version stays 1.

### Port contract

A `.aimodel` bundle exports one runtime function per compiled TFLite subgraph.
The LiteRT dispatch op that stands in for the subgraph names the function in
its `name` custom option and lists the subgraph's input and output tensors as
its operands; the dispatch runtime must hand every operand buffer to the right
function port. `functions` records that binding so that it never has to be
inferred from the runtime's own metadata:

*   `functions[i].name` is the function's entry point, identical to the
    dispatch op's `name`. Names are unique within a container.
*   `functions[i].inputs[j]` describes the function argument that binds the
    dispatch op's `j`-th input tensor; `functions[i].outputs[j]` likewise for
    the `j`-th output tensor. Both lists may be empty.
*   A port's `name` is the argument or result name the compiled function
    declares, `shape` is its static shape (empty for a scalar, every dimension
    `>= 0`) and `element_type` its element type. The `LcaiElementType` values
    are the numeric values of the TFLite schema's `tflite.TensorType`, so a
    port's type is the type of the TFLite tensor it binds.

Function and port names are non-empty, valid UTF-8, contain no NUL byte and
are at most 255 bytes long. Port names are unique among the inputs of a
function and, separately, among its outputs; the same name may appear as an
input and as an output, and in several functions. Readers reject containers
that violate any of these rules, that use an `element_type` outside the
enumeration, or that exceed the limits below, with
`kLiteRtStatusErrorInvalidArgument`; they treat a missing `functions` field as
an empty list.

The field was added after the first version-1 writers shipped (see
[Versioning](#versioning)): containers written without it still parse, and
readers that predate it ignore it. Current writers always emit it.

### Limits

Limit                                  | Value           | Rationale
-------------------------------------- | --------------- | ---------
Manifest size (`4 + N`)                | `< 2^31` bytes  | FlatBuffers verifier limit.
Number of entries in `files`           | `<= 65536`      | Bounds the number of files an extraction creates on disk. Real bundles contain a handful.
Length of one path component           | `<= 255` bytes  | `NAME_MAX`; guarantees the path can be created locally.
Number of entries in `functions`       | `<= 4096`       | Bounds the port tables a reader materializes. One per compiled subgraph in practice.
Inputs, and separately outputs, of one function | `<= 4096` | Same.
Total ports across all functions       | `<= 65536`      | Bounds aggregate port tables across all functions.
Rank of one port shape                 | `<= 8`          | Bounds tensor dimensions per port.
Length of a function or port name      | `<= 255` bytes  | Matches the path component limit; CoreAI port names are short identifiers.
Container length, file offsets, sizes  | 64-bit          | Limited only by the enclosing format and by `size_t` on the reading platform.

### Tolerated slack

Readers ignore, rather than reject, two kinds of slack so that writers have
freedom in how they pad:

*   bytes between the end of the manifest (`4 + N`) and `data_offset`, and
*   bytes after the end of the last file range up to the end of the container.

Writers emit zeros in both places.

## Versioning

*   The file identifier `"LCAI"` and the size-prefixed layout never change. A
    reader that finds anything else at bytes `[8, 12)` is not looking at an
    LCAI container of any version.
*   **Compatible changes** add optional fields to `LcaiManifest` or
    `LcaiFileEntry` in the usual FlatBuffers way. Readers of version 1 ignore
    fields they do not know, so such changes keep `version` at 1 and must not
    alter the meaning of the existing fields or of the data region. The
    `functions` field is such a change: it was appended as the last field of
    `LcaiManifest` with `version` still at 1, old containers parse as having
    no functions, and new tables (`LcaiPort`, `LcaiFunction`) may themselves
    gain optional fields the same way.
*   **Incompatible changes** (a different layout, a changed meaning of an
    existing field, mandatory new fields) bump `version`. Readers reject a
    container whose `version` differs from the one they implement with
    `kLiteRtStatusErrorIncompatibleByteCodeVersion` and must not try to
    interpret its data region.

A reader that finds a structurally malformed container (bad identifier,
manifest that does not verify, out-of-range or misaligned offsets, invalid
paths, overlapping ranges, and so on) reports
`kLiteRtStatusErrorInvalidArgument`.

The schema carries no model state (for example recurrent state or KV-cache
ports). Version 1 containers describe stateless `.aimodel` bundles only; a
future revision that needs state metadata is expected to add it as optional
fields of `LcaiFunction` or `LcaiPort`.

## Producer and consumer

### Writing (AOT compiler)

The AOT compiler's CoreAI backend compiles a model into an `.aimodel` directory,
walks it recursively, rejects anything that is not a regular file, sorts the
relative paths by their UTF-8 bytes, and builds the container in two passes:
first the manifest with every `offset` and `size` filled in and the port
contract of the compiled functions, then the data region. The container is
embedded as a TFLite buffer at an 8-byte-aligned offset of the `.tflite` file,
and the dispatch op that references it records the buffer's location in its
custom options, as for every other LiteRT dispatch backend. The same bytes can
also be written to a standalone `.lcai` file for inspection and testing.

### Reading (dispatch runtime)

The dispatch runtime receives the container as an in-memory byte range and
calls [`litert::apple_coreai::ExtractedAiModel::Create`](../utils/lcai_extraction_util.h),
which

1.  validates the container with `ParseLcaiContainer` (without touching the
    filesystem; malformed containers never create files) and keeps the port
    contract it declares (`ExtractedAiModel::functions()`),
2.  creates a private directory `<parent>/litert_coreai_XXXXXX` (mode `0700`,
    unique suffix from `mkdtemp(3)`; `<parent>` defaults to the system
    temporary directory),
3.  writes every file to `<that directory>/<bundle directory>/<path>` (see
    [Bundle directory name](#bundle-directory-name)) with mode
    `0600`, creating intermediate directories with mode `0700` and every file
    with `O_EXCL | O_NOFOLLOW` so that pre-existing entries or planted symlinks
    cause a failure instead of being followed, and
4.  on any failure removes everything it created and reports
    `kLiteRtStatusErrorFileIO`.

The resulting bundle directory is what the CoreAI runtime loads. The
`ExtractedAiModel` object owns the directory and removes it on destruction, so
it must outlive every use of the bundle by the CoreAI runtime.

The extraction directory is scratch space, not a cache: every model load
writes a full copy of the bundle, which costs as much disk space as the
model's weights and adds the time to write them to the load latency, and the
copy is never reused by a later load. The dispatch runtime holds a loaded
model, and with it its directory, until the last invocation context that uses
it is destroyed. `<parent>` is the `model_cache_directory` runtime option when
set. Directories left behind by a process that was killed mid-way are
recognizable by the `litert_coreai_` prefix. Neither the extraction utility
nor the dispatch runtime removes them, because a directory with that prefix
may belong to another live process; deployments that set
`model_cache_directory` to a private location should clear it while no
process uses it. The `keep_model_cache` runtime option is the exception: with
it, the bundle is extracted to the content-addressed directory
`<parent>/litert_coreai_cache_<digest>/main.aimodel[c]`, which stays on disk and
is reused by later loads, including loads in other processes.

### Example

A bundle with two files, `main.mlirb` (13 bytes) and `weights/w.bin` (3 bytes),
whose manifest happens to take `N = 148` bytes, is laid out as

```
offset   contents
0        size prefix          94 00 00 00          (N = 148)
4        LcaiManifest         ... "LCAI" at 8 ...  (148 bytes)
152      data_offset          data region starts (152 is a multiple of 8)
152      main.mlirb           13 bytes             files[0]: offset 0,  size 13
165      padding              3 zero bytes
168      weights/w.bin        3 bytes              files[1]: offset 16, size 3
171      end of container
```

Extracting it yields

```
<parent>/litert_coreai_Ab3xYz/
└── main.aimodel/
    ├── main.mlirb
    └── weights/
        └── w.bin
```
