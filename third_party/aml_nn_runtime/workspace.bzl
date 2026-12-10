# Copyright 2026 Amlogic, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Workspace: one fetch of aml_compiler_core + nnsdk from amlnn-toolkit nn_runtime."""

# Pin Amlogic-NN/amlnn-toolkit main. Bump COMMIT, strip_prefix, and sha256 together.
# Source tree: amlnn_runtime/nn_runtime/{aml_compiler_core,nnsdk}
_AML_TOOLKIT_COMMIT = "a1e625f9c842cff3949b036deb85b2570022bbea"
_AML_TOOLKIT_SHA256 = "c393160eb3054753514899ca6c0ce28e208862c46dede48b90b8ecf2e9c9490d"

def _aml_nn_runtime_impl(ctx):
    local = ctx.getenv("LITERT_AML_NN_RUNTIME")
    if local:
        host_os = ctx.os.name.lower()
        if "windows" not in host_os and not local.startswith("/"):
            fail("LITERT_AML_NN_RUNTIME must be an absolute path.")
        sdk = ctx.path(local)
        if not sdk.is_dir:
            fail("LITERT_AML_NN_RUNTIME is not a directory: %s" % local)
        for child in sdk.readdir():
            ctx.symlink(child, child.basename)
    else:
        # Default: fetch the pinned SDK from GitHub. The archive includes Git
        # LFS objects, so the bundled .so files are real ELF libraries.
        ctx.download_and_extract(
            url = ctx.attr.url,
            sha256 = ctx.attr.sha256,
            stripPrefix = ctx.attr.strip_prefix,
        )
    ctx.delete("BUILD.bazel")
    ctx.symlink(ctx.attr.build_file, "BUILD.bazel")

_aml_nn_runtime_repo = repository_rule(
    implementation = _aml_nn_runtime_impl,
    environ = [
        "LITERT_AML_NN_RUNTIME",
    ],
    attrs = {
        "build_file": attr.label(allow_single_file = True),
        "sha256": attr.string(),
        "strip_prefix": attr.string(),
        "url": attr.string(),
    },
)

def aml_npu_nn_runtime():
    """Register @aml_npu_nn_runtime.

    The pinned amlnn-toolkit archive is fetched from GitHub by default (no
    environment variable needed). LITERT_AML_NN_RUNTIME = absolute path
    containing nnsdk/ and aml_compiler_core/ overrides the download with a
    local SDK.
    """
    _aml_nn_runtime_repo(
        name = "aml_npu_nn_runtime",
        build_file = "@//third_party/aml_nn_runtime:aml_nn_runtime.BUILD",
        sha256 = _AML_TOOLKIT_SHA256,
        strip_prefix = "amlnn-toolkit-%s/amlnn_runtime/nn_runtime" % _AML_TOOLKIT_COMMIT,
        url = "https://github.com/Amlogic-NN/amlnn-toolkit/archive/%s.tar.gz" % _AML_TOOLKIT_COMMIT,
    )
