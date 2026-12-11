/* Framework-neutral host layer over the runner (npudsl_runner.h): what every inference-framework adapter needs and
 * nothing any one framework does.
 *
 *   tensors   npudsl_tensor_source: where the model's source tensors come from. A GGUF reader ships here
 *             (npudsl_gguf_*: a mapped file, or GGUF bytes the host maps itself, e.g. a section of a container file);
 *             a framework that already holds the tensors (llama.cpp's ggml graph) supplies its own `find`.
 *   catalog   npudsl_catalog: the model packages that are available -- model.json files, package directories,
 *             directories of packages, or host-provided package files (npudsl_files).
 *   lm        npudsl_lm: the language model ready to run. npudsl_lm_open picks the first catalog package built for
 *             this NPU whose weights it can get (from the tensor source, else its blob package), creates and fills
 *             its runner; then append tokens (prefill in kernel-sized chunks, or a decode step), read the last
 *             token's logits, rewind, reset, snapshot through the runner.
 *
 * An adapter maps its framework's calls onto npudsl_lm (tokens in, logits out, positions) and its model container
 * onto a catalog and a tensor source; models are entirely described by their packages, so a new model needs a new
 * package, not a new adapter.
 *
 * Errors as in npudsl_runner.h. Not thread-safe: one caller at a time per object. */
#ifndef NPUDSL_HOST_H
#define NPUDSL_HOST_H

#include "npudsl_runner.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- tensors ---------------------------------------------------------------------------------------------- */

typedef struct npudsl_tensor {
    size_t struct_size;
    const char * name;
    const char * type;          /* ggml type name ("f32", "f16", "bf16", "q4_0", "q8_0", ...) */
    uint32_t n_dims;
    int64_t ne[4];              /* innermost first, trailing dimensions 1 */
    const void * data;
    uint64_t bytes;
} npudsl_tensor;

typedef struct npudsl_tensor_source {
    size_t struct_size;
    void * ctx;
    const char * format;        /* naming and typing of the tensors, as manifests' sources.format: "gguf" */
    /* fill *out (its struct_size set by the caller) and return NPUDSL_OK, or return NPUDSL_ENOTFOUND */
    int (*find)(void * ctx, const char * name, npudsl_tensor * out);
    int file_backed;            /* 1: the data is a read-only file mapping whose pages can be dropped and re-read */
} npudsl_tensor_source;

typedef struct npudsl_gguf npudsl_gguf;

/* Map a GGUF file (v2 or v3) read-only. */
int npudsl_gguf_open(const char * path, npudsl_gguf ** out, char * err, size_t err_size);
/* Read GGUF bytes the caller keeps mapped for the reader's lifetime (no copy). */
int npudsl_gguf_open_memory(const void * data, uint64_t bytes, npudsl_gguf ** out, char * err, size_t err_size);
void npudsl_gguf_free(npudsl_gguf * gguf);
uint64_t npudsl_gguf_tensor_count(const npudsl_gguf * gguf);
int npudsl_gguf_tensor(const npudsl_gguf * gguf, uint64_t index, npudsl_tensor * out);
int npudsl_gguf_find(const npudsl_gguf * gguf, const char * name, npudsl_tensor * out);
/* metadata: a string value (NULL if absent or not a string), an unsigned integer value (NPUDSL_ENOTFOUND) */
const char * npudsl_gguf_string(const npudsl_gguf * gguf, const char * key);
int npudsl_gguf_uint(const npudsl_gguf * gguf, const char * key, uint64_t * out);
/* the GGUF as a tensor source (format "gguf"), valid while the reader lives */
npudsl_tensor_source npudsl_gguf_source(npudsl_gguf * gguf);

/* ---- catalog ---------------------------------------------------------------------------------------------- */

typedef struct npudsl_catalog npudsl_catalog;

npudsl_catalog * npudsl_catalog_create(void);
void npudsl_catalog_free(npudsl_catalog * catalog);
/* A model.json, a package directory (holding model.json) or a directory of package directories (sorted by name).
 * Returns the number of packages added (>= 0) or a negative error; unusable packages are skipped and noted in the
 * log. */
int npudsl_catalog_add_path(npudsl_catalog * catalog, const char * path);
/* Every entry of a PATH-style list (':' separated, ';' on Windows). */
int npudsl_catalog_add_path_list(npudsl_catalog * catalog, const char * list);
/* One package of host files (npudsl_model_load_files: release is called once, also on failure). 1 or < 0. */
int npudsl_catalog_add_files(npudsl_catalog * catalog, const npudsl_files * files);
/* ---- bundles: packages in one contiguous byte string (e.g. the bytecode of a LiteRT DISPATCH_OP) ---------------------
 * Little-endian:
 *   char     magic[8]   NPUDSL_BUNDLE_MAGIC ("NPUDSL\0\0")
 *   uint32   version    NPUDSL_BUNDLE_VERSION
 *   uint32   n_files
 *   n_files entries: uint64 offset (from the bundle's first byte), uint64 bytes, uint32 name_bytes, name (no NUL),
 *                    zero padding to a multiple of 8
 *   the files, at their offsets (the writer aligns them to 64 bytes)
 * A name is "<package>/<file>"; every "<package>/model.json" is a package whose files are those named "<package>/...".
 * A host tests the first NPUDSL_BUNDLE_MAGIC_BYTES bytes itself (no library needed to route a bytecode). */
#define NPUDSL_BUNDLE_MAGIC "NPUDSL\0\0"
#define NPUDSL_BUNDLE_MAGIC_BYTES 8
#define NPUDSL_BUNDLE_VERSION 1
/* Every package of the bundle, read in place: `data` must stay valid while the catalog's models live (an lm opened from
 * them no longer needs it). `label` names the bundle in the log. Returns the number of packages added, or < 0
 * (NPUDSL_EINVAL: not a bundle, or a malformed one). */
int npudsl_catalog_add_bundle(npudsl_catalog * catalog, const void * data, uint64_t bytes, const char * label);
uint32_t npudsl_catalog_count(const npudsl_catalog * catalog);
const npudsl_model * npudsl_catalog_model(const npudsl_catalog * catalog, uint32_t index);
/* What adding packages found, one line per package added or skipped; valid until the next call on the catalog. */
const char * npudsl_catalog_log(const npudsl_catalog * catalog);

/* ---- lm --------------------------------------------------------------------------------------------------- */

typedef struct npudsl_lm npudsl_lm;

enum { NPUDSL_LOG_ERROR = 0, NPUDSL_LOG_WARN = 1, NPUDSL_LOG_INFO = 2 };

typedef struct npudsl_lm_options {
    size_t struct_size;
    uint32_t n_ctx;                  /* 0: the package's max_seq */
    /* Converted weights are a second copy of the sources in NPU-visible memory. -1 (default): when both copies would
     * not comfortably fit (more than half the physical memory), a file-backed source's pages are released before the
     * runner allocates and read ahead just before each conversion; 0 never; 1 always. */
    int32_t release_source_pages;
    void (*log)(void * ctx, int level, const char * message);   /* NULL: silent */
    void * log_ctx;
} npudsl_lm_options;

/* Pick, create and fill. `weights` may be NULL (blob packages only). On failure `err` says why each package of the
 * catalog was not taken. The catalog may be freed afterwards. */
int npudsl_lm_open(const npudsl_catalog * catalog, const npudsl_tensor_source * weights, const npudsl_lm_options * options,
                   npudsl_lm ** out, char * err, size_t err_size);
/* Open the package the host chose (a catalog's npudsl_catalog_model, or npudsl_model_load), e.g. the one a framework's
 * graph matches. With `weights` its sources are imported from them (every one must be there and accepted, else
 * NPUDSL_ENOTFOUND says which); without, its blob package is read. The model may be freed afterwards. */
int npudsl_lm_open_model(const npudsl_model * model, const npudsl_tensor_source * weights, const npudsl_lm_options * options,
                         npudsl_lm ** out, char * err, size_t err_size);
void npudsl_lm_free(npudsl_lm * lm);
const char * npudsl_lm_error(const npudsl_lm * lm);
/* the package chosen; its strings are valid while the lm lives */
const npudsl_model_info * npudsl_lm_info(const npudsl_lm * lm);
const char * npudsl_lm_origin(const npudsl_lm * lm);
/* the runner, for statistics and state inspection (do not free it; eval, reset, rewind and restore through the lm) */
npudsl_runner * npudsl_lm_runner(npudsl_lm * lm);
size_t npudsl_lm_position(const npudsl_lm * lm);
uint32_t npudsl_lm_n_ctx(const npudsl_lm * lm);

/* Evaluate `n` tokens after the current position: a decode step for n == 1, else prefill in chunks of what one prefill
 * launch takes (npudsl_model_info::prefill_tokens; only the last chunk computes logits). Afterwards npudsl_lm_logits / npudsl_lm_argmax give the last
 * token's. Errors leave the position at the last completed chunk (check npudsl_lm_position); a device error (a
 * nonfinite logit included: with a kernel argmax, a lone one away from it is reported by npudsl_lm_logits) poisons
 * the lm. */
int npudsl_lm_append(npudsl_lm * lm, const uint32_t * tokens, size_t n);
/* npudsl_lm_append for tokens whose logits nobody reads (a prompt whose last token the host evaluates later, a
 * replay): every chunk only fills the state, so a prefill kernel that only fills the caches needs no decode launch.
 * Afterwards there are no logits (npudsl_lm_logits NULL, npudsl_lm_argmax -1). */
int npudsl_lm_fill(npudsl_lm * lm, const uint32_t * tokens, size_t n);
/* `vocab` FP32 logits of the last appended token, read out of NPU memory, checked and converted (and softcapped) at
 * the first call after the append; NULL when no token was appended since open, reset, rewind, restore or a fill, or
 * when reading them found a device error (npudsl_lm_error says which; the lm is poisoned). */
const float * npudsl_lm_logits(const npudsl_lm * lm);
/* the greedy next token: the kernels' own argmax when the package has one (no logits are read), else the logits'
 * (-1 without logits) */
int64_t npudsl_lm_argmax(const npudsl_lm * lm);
/* Back to `pos` <= position: the state of the first `pos` tokens. When the runner can go back there
 * (npudsl_runner_can_rewind_to: KV caches) it drops the later positions; otherwise (recurrent state, a sliding window
 * that later tokens overwrote) the lm resets and evaluates its first `pos` tokens again (a prefill of pos tokens).
 * Logits are cleared. */
int npudsl_lm_rewind(npudsl_lm * lm, size_t pos);
int npudsl_lm_rewindable(const npudsl_lm * lm);   /* 1: rewinding to any position costs no evaluation */
int npudsl_lm_reset(npudsl_lm * lm);
/* The tokens evaluated so far (npudsl_lm_position of them); valid until the next call that changes the state. */
const uint32_t * npudsl_lm_tokens(const npudsl_lm * lm, size_t * n);
/* The state at the current position with its tokens (an opaque byte string, see npudsl_runner_snapshot), to restore
 * into this lm or another of the same package; restoring clears the logits. */
uint64_t npudsl_lm_snapshot_bytes(const npudsl_lm * lm);
int npudsl_lm_snapshot(npudsl_lm * lm, void * dst, uint64_t bytes);
int npudsl_lm_restore(npudsl_lm * lm, const void * src, uint64_t bytes);

/* ---- the library boundary -------------------------------------------------------------------------------
 * The shared library (npudsl.dll / libnpudsl.so, CMake target npudsl) exports exactly one symbol,
 * npudsl_get_host_api. An adapter loads the library at run time (LoadLibrary / dlopen), resolves that symbol and
 * calls through the table: the framework's build needs this header only, never the DSL build (no generic_compute,
 * Level Zero or C runtime of ours in it), and one library serves every framework. The table only grows: check
 * struct_size covers the members you use, and `version`. */

#define NPUDSL_HOST_API_VERSION 1

#if defined(NPUDSL_SHARED_BUILD)
#    if defined(_WIN32)
#        define NPUDSL_EXPORT __declspec(dllexport)
#    else
#        define NPUDSL_EXPORT __attribute__((visibility("default")))
#    endif
#else
#    define NPUDSL_EXPORT
#endif

typedef struct npudsl_host_api {
    size_t struct_size;
    uint32_t version;           /* NPUDSL_HOST_API_VERSION the library was built with */
    uint32_t runner_version;    /* NPUDSL_RUNNER_API_VERSION */

    /* npudsl_runner.h */
    int (*model_get_info)(const npudsl_model *, npudsl_model_info *);
    const char * (*model_origin)(const npudsl_model *);
    int (*device_probe)(char *, size_t, uint32_t *, char *, size_t);
    int (*runner_counts)(const npudsl_runner *, npudsl_counts *);
    int (*runner_last_timing)(const npudsl_runner *, npudsl_timing *);
    int (*runner_setup_stats)(const npudsl_runner *, npudsl_setup_stats *);

    /* tensors */
    int (*gguf_open)(const char *, npudsl_gguf **, char *, size_t);
    int (*gguf_open_memory)(const void *, uint64_t, npudsl_gguf **, char *, size_t);
    void (*gguf_free)(npudsl_gguf *);
    uint64_t (*gguf_tensor_count)(const npudsl_gguf *);
    int (*gguf_tensor)(const npudsl_gguf *, uint64_t, npudsl_tensor *);
    int (*gguf_find)(const npudsl_gguf *, const char *, npudsl_tensor *);
    const char * (*gguf_string)(const npudsl_gguf *, const char *);
    int (*gguf_uint)(const npudsl_gguf *, const char *, uint64_t *);
    npudsl_tensor_source (*gguf_source)(npudsl_gguf *);

    /* catalog */
    npudsl_catalog * (*catalog_create)(void);
    void (*catalog_free)(npudsl_catalog *);
    int (*catalog_add_path)(npudsl_catalog *, const char *);
    int (*catalog_add_path_list)(npudsl_catalog *, const char *);
    int (*catalog_add_files)(npudsl_catalog *, const npudsl_files *);
    uint32_t (*catalog_count)(const npudsl_catalog *);
    const npudsl_model * (*catalog_model)(const npudsl_catalog *, uint32_t);
    const char * (*catalog_log)(const npudsl_catalog *);

    /* lm */
    int (*lm_open)(const npudsl_catalog *, const npudsl_tensor_source *, const npudsl_lm_options *, npudsl_lm **, char *, size_t);
    void (*lm_free)(npudsl_lm *);
    const char * (*lm_error)(const npudsl_lm *);
    const npudsl_model_info * (*lm_info)(const npudsl_lm *);
    const char * (*lm_origin)(const npudsl_lm *);
    npudsl_runner * (*lm_runner)(npudsl_lm *);
    size_t (*lm_position)(const npudsl_lm *);
    uint32_t (*lm_n_ctx)(const npudsl_lm *);
    int (*lm_append)(npudsl_lm *, const uint32_t *, size_t);
    const float * (*lm_logits)(const npudsl_lm *);
    int64_t (*lm_argmax)(const npudsl_lm *);
    int (*lm_rewind)(npudsl_lm *, size_t);
    int (*lm_rewindable)(const npudsl_lm *);
    int (*lm_reset)(npudsl_lm *);
    const uint32_t * (*lm_tokens)(const npudsl_lm *, size_t *);
    uint64_t (*lm_snapshot_bytes)(const npudsl_lm *);
    int (*lm_snapshot)(npudsl_lm *, void *, uint64_t);
    int (*lm_restore)(npudsl_lm *, const void *, uint64_t);
    /* appended after the first release: present when struct_size covers it */
    int (*lm_fill)(npudsl_lm *, const uint32_t *, size_t);
    int (*lm_open_model)(const npudsl_model *, const npudsl_tensor_source *, const npudsl_lm_options *, npudsl_lm **, char *, size_t);
    int (*catalog_add_bundle)(npudsl_catalog *, const void *, uint64_t, const char *);
} npudsl_host_api;

NPUDSL_EXPORT const npudsl_host_api * npudsl_get_host_api(void);
typedef const npudsl_host_api * (*npudsl_get_host_api_fn)(void);
#define NPUDSL_GET_HOST_API_SYMBOL "npudsl_get_host_api"

#ifdef __cplusplus
}
#endif

#endif /* NPUDSL_HOST_H */
