# Copyright 2024 Google LLC.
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

"""Common LiteRT Build Utilities."""

# copybara:uncomment_begin(google-only)
# load("//devtools/build_cleaner/skylark:build_defs.bzl", "register_extension_info")
# copybara:uncomment_end

load("@bazel_skylib//lib:selects.bzl", "selects")
load("@bazel_skylib//rules:copy_file.bzl", skylib_copy_file = "copy_file")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_shared_library.bzl", "cc_shared_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("//litert/build_common:special_rule.bzl", "litert_android_linkopts")

####################################################################################################
# Util

_LRT_SO_PREFIX = "libLiteRt"
_SO_EXT = ".so"
_SHARED_LIB_SUFFIX = "_so"

# Public

def if_oss(oss_value, google_value = []):  # buildifier: disable=unused-variable
    """Returns one of the arguments based on the non-configurable build env.

    Specifically, it does not return a `select`, and can be used to e.g.
    compute elements of list attributes.
    """
    return oss_value  # copybara:comment_replace return google_value

def if_google(google_value, oss_value = []):  # buildifier: disable=unused-variable
    """Returns one of the arguments based on the non-configurable build env.

    Specifically, it does not return a `select`, and can be used to e.g.
    compute elements of list attributes.
    """
    return oss_value  # copybara:comment_replace return google_value

def make_linkopt(opt):
    return "-Wl,{}".format(opt)

def to_path(label, get_parent = False):
    path = label.removeprefix("//").replace(":", "/")
    if not get_parent:
        return path
    return path[:path.rfind("/")]

def make_rpaths(rpaths):
    """Converts labels or paths into runpath directory entries.

    Args:
      rpaths: A list of target labels or directory paths.

    Returns:
      A linkopt string containing the colon-separated rpaths.
    """
    paths = []
    for rp in rpaths:
        if rp.startswith("@"):
            # Handle repository paths (E.g. @repo_name//:target/file.txt), relavant in OSS.
            repo_name, repo_targ = rp.removeprefix("@").split("//")
            pref = "//external/{}".format(repo_name)
            if repo_targ.startswith(":"):
                repo_path = pref + repo_targ
            else:
                repo_path = pref + "/" + repo_targ
            paths.append(to_path(repo_path, get_parent = True))
        elif ":" in rp:
            paths.append(to_path(rp, get_parent = True))
        else:
            paths.append(rp)

    return make_linkopt("-rpath={}".format(":".join(paths)))

def append_rule_kwargs(rule_kwargs, **append):
    for k, v in append.items():
        append_to = rule_kwargs.pop(k, [])
        append_to = append_to + v
        rule_kwargs[k] = append_to

def absolute_label(label, package_name = None):
    """Get the absolute label for a given label.

    Args:
      label: The label to convert to absolute.
      package_name: The package name to use if the label is relative.

    Returns:
      The absolute label.
    """
    if label.startswith("//") or label.startswith("@"):
        if ":" in label:
            return label
        return "%s:%s" % (label, label.rsplit("/", 1)[-1])
    if not package_name:
        package_name = native.package_name()
    if label.startswith(":"):
        return "//%s%s" % (package_name, label)
    if ":" in label:
        return "//%s/%s" % (package_name, label)
    return "//%s:%s" % (package_name, label)

# Private

def _valid_shared_lib_name(name):
    return name.endswith(_SHARED_LIB_SUFFIX)

def _valid_so_name(name):
    return name.startswith(_LRT_SO_PREFIX) and name.endswith(_SO_EXT)

def _make_target_ref(name):
    return ":{}".format(name)

def commandline_flag_copts():
    return select({
        "//litert:android": ["-DGOOGLE_COMMANDLINEFLAGS_FULL_API=1"] + if_oss(["-DABSL_FLAGS_STRIP_NAMES=0"]),
        "//litert:macos": ["-DGOOGLE_COMMANDLINEFLAGS_FULL_API=1"] + if_oss(["-DABSL_FLAGS_STRIP_NAMES=0"]),
        "//conditions:default": [],
    })

####################################################################################################
# Explicitly Link System Libraries ("ungrte")

_SYS_RPATHS_X86_64 = [
    "/usr/lib/x86_64-linux-gnu",
    "/lib/x86_64-linux-gnu",
]
_SYS_RPATHS_LINKOPT_X86_64 = make_rpaths(_SYS_RPATHS_X86_64)

_SYS_ELF_INTERPRETER_X86_64 = "/lib64/ld-linux-x86-64.so.2"
_SYS_ELF_INTERPRETER_LINKOPT_X86_64 = make_linkopt("--dynamic-linker={}".format(_SYS_ELF_INTERPRETER_X86_64))

####################################################################################################
# Symbol Hiding

_EXPORT_LRT_ONLY_SCRIPT_LINUX = "//litert/build_common:export_litert_only_linux.lds"
_EXPORT_LRT_ONLY_SCRIPT_DARWIN = "//litert/build_common:export_litert_only_darwin.lds"
_EXPORT_LRT_ONLY_LINKOPT_LINUX = make_linkopt("--version-script=$(location {})".format(_EXPORT_LRT_ONLY_SCRIPT_LINUX))
_EXPORT_LRT_ONLY_LINKOPT_DARWIN = make_linkopt("-exported_symbols_list,$(location {})".format(_EXPORT_LRT_ONLY_SCRIPT_DARWIN))

def symbol_opts():
    """Defines linker flags whether to include symbols or not."""
    return select({
        "//litert:litert_keep_symbols": [],
        "//litert:debug": [],
        "//litert:macos": [],
        "//litert:ios": [],
        "//litert:windows": [],
        "//conditions:default": [
            # Omit symbol table, for all non debug builds
            "-Wl,-s",
        ],
    })

def export_lrt_only_script():
    return select({
        "//litert:macos": [_EXPORT_LRT_ONLY_SCRIPT_DARWIN],
        "//litert:ios": [_EXPORT_LRT_ONLY_SCRIPT_DARWIN],
        "//litert:windows": [],
        "//conditions:default": [_EXPORT_LRT_ONLY_SCRIPT_LINUX],
    })

_LRT_ANDROID_PAGE_SIZE_LINKOPTS = [
    "-Wl,-z,max-page-size=16384",
    "-Wl,-z,common-page-size=16384",
    "-Wl,-z,separate-loadable-segments",
]

def export_lrt_only_linkopt():
    return select({
        "//litert:android": _LRT_ANDROID_PAGE_SIZE_LINKOPTS + [_EXPORT_LRT_ONLY_LINKOPT_LINUX],
        "//litert:macos": [_EXPORT_LRT_ONLY_LINKOPT_DARWIN],
        "//litert:ios": [_EXPORT_LRT_ONLY_LINKOPT_DARWIN],
        "//litert:windows": [],
        "//conditions:default": [_EXPORT_LRT_ONLY_LINKOPT_LINUX],
    }) + symbol_opts()

_EXPORT_LRT_RUNTIME_ONLY_SCRIPT_LINUX = "//litert/build_common:export_litert_runtime_only_linux.lds"
_EXPORT_LRT_RUNTIME_ONLY_SCRIPT_DARWIN = "//litert/build_common:export_litert_runtime_only_darwin.lds"
_EXPORT_LRT_RUNTIME_ONLY_LINKOPT_LINUX = make_linkopt("--version-script=$(location {})".format(_EXPORT_LRT_RUNTIME_ONLY_SCRIPT_LINUX))
_EXPORT_LRT_RUNTIME_ONLY_LINKOPT_DARWIN = make_linkopt("-exported_symbols_list,$(location {})".format(_EXPORT_LRT_RUNTIME_ONLY_SCRIPT_DARWIN))

# TODO b/391390553: Add "-Wl,--no-undefined" to make sure all symbols are defined.
_EXPORT_LRT_COMMON_LINKOPTS_LINUX = [
    "-Wl,--no-export-dynamic",  # Only inc syms referenced by dynamic obj.
    "-Wl,--gc-sections",  # Eliminate unused code and data.
    "-Wl,--as-needed",  # Don't link unused libs.a
]

def export_lrt_runtime_only_script():
    return select({
        "//litert:macos": [_EXPORT_LRT_RUNTIME_ONLY_SCRIPT_DARWIN],
        "//litert:ios": [_EXPORT_LRT_RUNTIME_ONLY_SCRIPT_DARWIN],
        "//litert:windows": [],
        "//conditions:default": [_EXPORT_LRT_RUNTIME_ONLY_SCRIPT_LINUX],
    })

def export_lrt_runtime_only_linkopt():
    return select({
        "//litert:android": _EXPORT_LRT_COMMON_LINKOPTS_LINUX + _LRT_ANDROID_PAGE_SIZE_LINKOPTS + [_EXPORT_LRT_RUNTIME_ONLY_LINKOPT_LINUX],
        "//litert:macos": [_EXPORT_LRT_RUNTIME_ONLY_LINKOPT_DARWIN],
        "//litert:ios": [_EXPORT_LRT_RUNTIME_ONLY_LINKOPT_DARWIN],
        "//litert:windows": [],
        "//conditions:default": _EXPORT_LRT_COMMON_LINKOPTS_LINUX + [_EXPORT_LRT_RUNTIME_ONLY_LINKOPT_LINUX],
    }) + symbol_opts()

_EXPORT_LRT_TFLITE_RUNTIME_SCRIPT_LINUX = "//litert/build_common:export_litert_tflite_runtime_linux.lds"
_EXPORT_LRT_TFLITE_RUNTIME_SCRIPT_DARWIN = "//litert/build_common:export_litert_tflite_runtime_darwin.lds"
_EXPORT_LRT_TFLITE_RUNTIME_LINKOPT_LINUX = make_linkopt("--version-script=$(location {})".format(_EXPORT_LRT_TFLITE_RUNTIME_SCRIPT_LINUX))
_EXPORT_LRT_TFLITE_RUNTIME_LINKOPT_DARWIN = make_linkopt("-exported_symbols_list,$(location {})".format(_EXPORT_LRT_TFLITE_RUNTIME_SCRIPT_DARWIN))

def export_lrt_tflite_runtime_script():
    return select({
        "//litert:macos": [_EXPORT_LRT_TFLITE_RUNTIME_SCRIPT_DARWIN],
        "//litert:ios": [_EXPORT_LRT_TFLITE_RUNTIME_SCRIPT_DARWIN],
        "//litert:windows": [],
        "//conditions:default": [_EXPORT_LRT_TFLITE_RUNTIME_SCRIPT_LINUX],
    })

def export_lrt_tflite_runtime_linkopt():
    return select({
        "//litert:android": _EXPORT_LRT_COMMON_LINKOPTS_LINUX + _LRT_ANDROID_PAGE_SIZE_LINKOPTS + [_EXPORT_LRT_TFLITE_RUNTIME_LINKOPT_LINUX],
        "//litert:macos": [_EXPORT_LRT_TFLITE_RUNTIME_LINKOPT_DARWIN],
        "//litert:ios": [_EXPORT_LRT_TFLITE_RUNTIME_LINKOPT_DARWIN],
        "//litert:windows": [],
        "//conditions:default": _EXPORT_LRT_COMMON_LINKOPTS_LINUX + [_EXPORT_LRT_TFLITE_RUNTIME_LINKOPT_LINUX],
    }) + symbol_opts()

_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_LINUX = "//litert/build_common:export_litert_gpu_accelerator_linux.lds"
_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_DARWIN = "//litert/build_common:export_litert_gpu_accelerator_darwin.lds"
_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_LINUX = make_linkopt("--version-script=$(location {})".format(_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_LINUX))
_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_DARWIN = make_linkopt("-exported_symbols_list,$(location {})".format(_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_DARWIN))

def gpu_accelerator_exported_symbols_script():
    return select({
        "//litert:macos": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_DARWIN],
        "//litert:ios": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_DARWIN],
        "//litert:windows": [],
        "//conditions:default": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_LINUX],
    })

def gpu_accelerator_exported_symbols_linkopt():
    return select({
        "//litert:android": _EXPORT_LRT_COMMON_LINKOPTS_LINUX + _LRT_ANDROID_PAGE_SIZE_LINKOPTS + [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_LINUX],
        "//litert:macos": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_DARWIN],
        "//litert:ios": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_DARWIN],
        "//litert:windows": [],
        "//conditions:default": _EXPORT_LRT_COMMON_LINKOPTS_LINUX + [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_LINUX],
    }) + symbol_opts()

_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_LINUX = "//litert/build_common:export_litert_gpu_accelerator_linux.lds"
_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_DARWIN = "//litert/build_common:export_litert_gpu_accelerator_darwin.lds"
_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_LINUX = make_linkopt("--version-script=$(location {})".format(_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_LINUX))
_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_DARWIN = make_linkopt("-exported_symbols_list,$(location {})".format(_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_DARWIN))

def gpu_accelerator_exported_symbols_script():
    return select({
        "@platforms//os:linux": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_LINUX],
        "@platforms//os:android": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_LINUX],
        "@platforms//os:chromiumos": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_LINUX],
        "@platforms//os:macos": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_DARWIN],
        "@platforms//os:ios": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_SCRIPT_DARWIN],
        "//conditions:default": [],
    })

def gpu_accelerator_exported_symbols_linkopt():
    return select({
        "@platforms//os:linux": _EXPORT_LRT_COMMON_LINKOPTS_LINUX + [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_LINUX],
        "@platforms//os:android": _EXPORT_LRT_COMMON_LINKOPTS_LINUX + [
            "-Wl,-z,max-page-size=16384",
            "-Wl,-z,common-page-size=16384",
            "-Wl,-z,separate-loadable-segments",
            _GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_LINUX,
        ],
        "@platforms//os:chromiumos": _EXPORT_LRT_COMMON_LINKOPTS_LINUX + [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_LINUX],
        "@platforms//os:macos": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_DARWIN],
        "@platforms//os:ios": [_GPU_ACCELERATOR_EXPORTED_SYMBOLS_LINKOPT_DARWIN],
        "//conditions:default": [],
    }) + symbol_opts()

####################################################################################################
# Macros

# Private

def _litert_base(
        rule,
        ungrte = False,
        enable_new_dtags = False,
        **cc_rule_kwargs):
    """
    Base rule for LiteRT targets.

    Args:
      rule: The underlying rule to use (e.g., cc_test, cc_library).
      ungrte: Whether to link against system libraries ("ungrte"). Even if
      ungrte is set to true by the library, ungrte might not happen. An
      additional build flag "ungrte" will also be inspected to determine whether
      the behavior should occur. The default behavior without specifying the
      build flag is to always ungrte.
      enable_new_dtags: Emit ELF RUNPATH instead of RPATH, allowing an explicit
      LD_LIBRARY_PATH to select runtime libraries ahead of bundled libraries.
      **cc_rule_kwargs: Keyword arguments to pass to the underlying rule.
    """

    _DEFAULT_LINK_OPTS = ["-Wl,--enable-new-dtags" if enable_new_dtags else "-Wl,--disable-new-dtags"]

    _UNGRTE_LINK_OPTS = [_SYS_ELF_INTERPRETER_LINKOPT_X86_64, _SYS_RPATHS_LINKOPT_X86_64]

    if ungrte:
        append_rule_kwargs(
            cc_rule_kwargs,
            linkopts = selects.with_or({
                ("//conditions:default", "//litert/build_common:linux_x86_64_grte"): _DEFAULT_LINK_OPTS,
                "//litert:macos": [],
                "//litert:ios": [],
                "//litert:windows": [],
                "//litert/build_common:linux_x86_64_ungrte": _UNGRTE_LINK_OPTS + _DEFAULT_LINK_OPTS,
            }),
        )

    else:
        append_rule_kwargs(
            cc_rule_kwargs,
            linkopts = select({
                "//litert:macos": [],
                "//litert:ios": [],
                "//litert:windows": [],
                "//conditions:default": _DEFAULT_LINK_OPTS,
            }),
        )

    rule(**cc_rule_kwargs)

# Public

def litert_test(
        ungrte = False,
        use_sys_malloc = False,
        no_main = False,
        **cc_test_kwargs):
    """
    LiteRT test rule.

    Args:
      ungrte: Whether to link against system libraries ("ungrte").
      use_sys_malloc: Whether to use the system malloc.
      no_main: Whether to use the default main function.
      **cc_test_kwargs: Keyword arguments to pass to the underlying rule.
    """

    if use_sys_malloc:
        # copybara:uncomment_begin(google-only)
        # cc_test_kwargs["malloc"] = "//base:system_malloc"
        # append_rule_kwargs(
        # cc_test_kwargs,
        # args = ["--heap_check="],
        # )
        # copybara:uncomment_end
        # copybara:comment_begin(oss-only)
        pass
        # copybara:comment_end

    if not no_main:
        append_rule_kwargs(
            cc_test_kwargs,
            deps = ["@com_google_googletest//:gtest_main"],
        )

    _litert_base(
        cc_test,
        ungrte,
        **cc_test_kwargs
    )

def litert_lib(
        ungrte = False,
        **cc_lib_kwargs):
    """
    LiteRT library rule.

    Args:
      ungrte: Whether to link against system libraries ("ungrte").
      **cc_lib_kwargs: Keyword arguments to pass to the underlying rule.
    """
    _litert_base(
        cc_library,
        ungrte,
        **cc_lib_kwargs
    )

def litert_test_lib(
        ungrte = False,
        **cc_lib_kwargs):
    """
    LiteRT test library rule.
    """
    append_rule_kwargs(
        cc_lib_kwargs,
        deps = ["@com_google_googletest//:gtest_main"],
    )

    _litert_base(
        cc_library,
        ungrte,
        testonly = True,
        **cc_lib_kwargs
    )

def litert_bin(
        ungrte = False,
        export_litert_only = False,
        enable_new_dtags = False,
        **cc_bin_kwargs):
    """
    LiteRT binary rule.

    Args:
      ungrte: Whether to link against system libraries ("ungrte").
      export_litert_only: Whether to export only LiteRT symbols.
      enable_new_dtags: Emit ELF RUNPATH so LD_LIBRARY_PATH can select a pinned runtime.
      **cc_bin_kwargs: Keyword arguments to pass to the underlying rule.
    """
    if export_litert_only:
        append_rule_kwargs(
            cc_bin_kwargs,
            linkopts = export_lrt_only_linkopt(),
            deps = export_lrt_only_script(),
        )

    _litert_base(
        cc_binary,
        ungrte,
        enable_new_dtags = enable_new_dtags,
        **cc_bin_kwargs
    )

def litert_dynamic_lib(
        name,
        shared_lib_name,
        so_name,
        export_litert_only = False,
        ungrte = False,
        **cc_lib_kwargs):
    """
    LiteRT dynamic library rule.

    Args:
      name: The name of the library.
      shared_lib_name: The name of the shared library.
      so_name: The name of the shared object file.
      export_litert_only: Whether to export only LiteRT symbols.
      ungrte: Whether to link against system libraries ("ungrte").
      **cc_lib_kwargs: Keyword arguments to pass to the underlying rule.
    """
    if not _valid_shared_lib_name(shared_lib_name):
        fail("\"shared_lib_name\" must end with \"_so\"")
    if not _valid_so_name(so_name):
        fail("\"so_name\" must be \"libLiteRt*.so\"")

    lib_name = name
    cc_lib_kwargs["name"] = lib_name

    lib_target_ref = _make_target_ref(lib_name)

    vis = cc_lib_kwargs.get("visibility", None)

    # Share tags for all targets.
    tags = cc_lib_kwargs.get("tags", [])

    # Share `testonly` for all targets, so that test-only libraries (for example
    # dispatch libraries backed by fakes) can be packaged as shared libraries.
    testonly = cc_lib_kwargs.get("testonly", None)

    litert_lib(
        ungrte = ungrte,
        **cc_lib_kwargs
    )

    user_link_flags = []
    additional_linker_inputs = []
    if export_litert_only:
        user_link_flags = export_lrt_only_linkopt()
        additional_linker_inputs = export_lrt_only_script()
    cc_shared_library(
        name = shared_lib_name,
        shared_lib_name = so_name,
        user_link_flags = user_link_flags,
        additional_linker_inputs = additional_linker_inputs,
        tags = tags,
        testonly = testonly,
        visibility = vis,
        deps = [lib_target_ref],
    )

    # Workaround needed because `xeno_mobile_test` conflates target names with target output
    # files. Can be removed when we hand roll our own mobile_test wrapper.
    native.filegroup(
        name = so_name,
        srcs = [":" + shared_lib_name],
        tags = tags,
        testonly = testonly,
        visibility = vis,
    )

# copybara:uncomment_begin(google-only)
# register_extension_info(
#     extension = litert_dynamic_lib,
#     label_regex_map = {
#         "deps": "deps:{extension_name}",
#     },
# )
# copybara:uncomment_end

def litert_dispatch_api(
        name,
        shared_lib_name,
        so_name,
        srcs = [],
        hdrs = [],
        deps = [],
        static_srcs = [],
        static_defines = ["LITERT_USE_STATIC_LINKED_DISPATCH_API"],
        export_litert_only = True,
        **kwargs):
    """
    LiteRT Dispatch API library rule.

    This macro defines the following targets:
    - `{name}_common`: The cc_library containing the common sources and dependencies.
    - `{name}`: The cc_library for the dynamic dispatch API.
    - `{name}_so`: The cc_shared_library for the dynamic dispatch API.
    - `{name}_static`: The statically linked variant of the dispatch API (if provided).

    Args:
      name: The name of the library.
      shared_lib_name: The name of the shared library.
      so_name: The name of the shared object file.
      srcs: Source files for the library.
      hdrs: Header files for the library.
      deps: Dependencies for the library.
      static_srcs: Source files for the static library.
      static_defines: Defines for the static library.
      export_litert_only: Whether to export only LiteRT symbols.
      **kwargs: Keyword arguments to pass to the underlying rule.
    """
    common_name = name + "_common"

    dynamic_kwargs = dict(kwargs)

    kwargs_no_linkopts = dict(kwargs)
    if "linkopts" in kwargs_no_linkopts:
        kwargs_no_linkopts.pop("linkopts")

    litert_lib(
        name = common_name,
        srcs = srcs,
        hdrs = hdrs,
        deps = deps,
        alwayslink = 1,
        **kwargs_no_linkopts
    )

    litert_dynamic_lib(
        name = name,
        shared_lib_name = shared_lib_name,
        so_name = so_name,
        export_litert_only = export_litert_only,
        deps = [":" + common_name],
        **dynamic_kwargs
    )

    if static_srcs:
        static_kwargs = dict(kwargs_no_linkopts)
        static_kwargs["defines"] = kwargs.get("defines", []) + static_defines
        litert_lib(
            name = name + "_static",
            srcs = static_srcs,
            deps = [":" + common_name] + deps,
            alwayslink = 1,
            **static_kwargs
        )

def copy_file(name, src, target, visibility = None):
    skylib_copy_file(
        name = name,
        src = src,
        out = target,
        visibility = visibility,
    )

def gtest_main_no_heapcheck_deps():
    # copybara:uncomment_begin(google-only)
    # return ["//testing/base/public:gunit_main_no_heapcheck"]
    # copybara:uncomment_end
    # copybara:comment_begin(oss-only)
    return ["@com_google_googletest//:gtest_main"]
    # copybara:comment_end

def cc_library_with_testonly_vis(
        name,
        vis = "//litert:litert_internal_users",
        testonly_vis = "//litert:litert_public",
        rule = cc_library,
        **rule_kwargs):
    """
    Defines a cc_library with different visibilities for normal and testonly targets.

    This macro defines two cc_library targets:
    - `{name}`: A normal cc_library with the given `vis` visibility.
    - `{name}_testonly`: A testonly cc_library with the given `testonly_vis` visibility.

    Args:
      name: The name of the library.
      vis: The visibility for the normal cc_library target.
      testonly_vis: The visibility for the testonly cc_library target.
      rule: The underlying rule to use (e.g., cc_library).
      **rule_kwargs: Keyword arguments to pass to the underlying rule.
    """
    if "append" not in dir(vis):
        vis = [vis]
    if "append" not in dir(testonly_vis):
        testonly_vis = [testonly_vis]
    rule(
        name = name,
        visibility = vis,
        **rule_kwargs
    )
    rule(
        name = name + "_testonly",
        testonly = True,
        visibility = testonly_vis,
        **rule_kwargs
    )

def litert_c_api_library(
        name,
        srcs = [],
        hdrs = [],
        deps = [],
        header_deps = [],
        impl_deps = [],
        tags = [],
        header_kwargs = {},
        **kwargs):
    """
    Defines a LiteRT C API library with separate header and implementation targets.

    This macro defines three targets:
    - `{name}_header`: A cc_library containing only the headers.
    - `{name}_impl`: A cc_library containing the implementation (srcs) and internal dependencies.
    - `{name}` (alias): An alias that selects the implementation mode.

    Args:
      name: The name of the library.
      srcs: Source files for the implementation.
      hdrs: Public header files.
      deps: Dependencies for both header and implementation.
      header_deps: Optional dependencies for the header target only.
      impl_deps: Optional dependencies for the implementation target only.
      tags: Tags for the implementation target.
      header_kwargs: Additional arguments passed to the header target only.
      **kwargs: Additional arguments passed to the implementation cc_library.
    """
    cc_library(
        name = name + "_header",
        hdrs = hdrs,
        visibility = ["//litert:litert_internal_users"],
        deps = deps + header_deps,
        tags = tags + ["avoid_dep"],
        **header_kwargs
    )

    cc_library(
        name = name + "_impl",
        srcs = srcs,
        hdrs = hdrs,
        deps = deps + [":" + name + "_header"] + impl_deps,
        alwayslink = 1,
        tags = tags + ["avoid_dep"],
        **kwargs
    )

    native.alias(
        name = name,
        actual = select({
            "//litert:litert_runtime_link_mode_dynamic": ":" + name + "_header",
            "//litert:litert_runtime_link_mode_none": ":" + name + "_header",
            "//conditions:default": ":" + name + "_impl",
        }),
    )

def litert_accelerator_library(
        name,
        srcs = [],
        hdrs = [],
        visibility = None,
        deps = [],
        tags = [],
        shared_lib_name = "",
        macos_dylib = False,
        **kwargs):
    """
    Defines a LiteRT Accelerator library.

    This macro defines four targets:
    - `{name}`: A cc_library for static linking.
    - `{name}_runtimecapi`: A internal cc_library for dynamic linking.
    - `{name}_so`: A cc_shared_library for dynamic linking depends on `{name}_runtimecapi`.
    - `{name}_shared_lib`: A cc_library for dynamic linking depends on `{name}_so`.

    Args:
      name: The name of the library.
      srcs: Source files for the implementation.
      hdrs: Public header files.
      visibility: Visibility for the library.
      deps: Dependencies for both header and implementation.
      tags: Tags for the implementation target.
      shared_lib_name: The name of the shared library.
      macos_dylib: Whether to use for a macOS dylib.
      **kwargs: Additional arguments passed to the implementation cc_library.
    """
    cc_library(
        name = name,
        srcs = srcs,
        hdrs = hdrs,
        defines = ["LITERT_USE_STATIC_LINKED_GPU_ACCELERATOR"],
        visibility = visibility,
        deps = deps,
        tags = tags,
        alwayslink = 1,
        **kwargs
    )

    cc_library(
        name = name + "_runtimecapi",
        srcs = srcs,
        hdrs = hdrs,
        visibility = visibility,
        deps = deps,
        tags = tags,
        **kwargs
    )

    # TODO b/495569152 - Add support for macOS dylib and Windows dll.
    if macos_dylib == False:
        cc_shared_library(
            name = name + "_so",
            additional_linker_inputs = gpu_accelerator_exported_symbols_script(),
            shared_lib_name = shared_lib_name,
            user_link_flags = gpu_accelerator_exported_symbols_linkopt() + [
                "-Wl,-soname=" + shared_lib_name,
                "-Wl,--no-as-needed",
            ] + litert_android_linkopts() + [
                "-Wl,--as-needed",
            ],
            visibility = [
                "//third_party/odml/litert:__subpackages__",
                "//litert:litert_internal_users",
            ],
            deps = [name + "_runtimecapi"],
        )

        cc_library(
            name = name + "_shared_lib",
            srcs = [name + "_so"],
            linkstatic = 1,
            visibility = [
                "//third_party/odml/litert:__subpackages__",
                "//litert:__subpackages__",
            ],
        )

####################################################################################################
# Per-Target Build Configuration Rules

_BUILD_INCLUDE_SETTING = "//litert/build_common:build_include"
_CPU_BACKEND_SETTING = "//litert/build_common:cpu_backend"

def _litert_config_transition_impl(settings, attr):
    return {
        _BUILD_INCLUDE_SETTING: attr.build_include or settings[_BUILD_INCLUDE_SETTING],
        _CPU_BACKEND_SETTING: attr.cpu_backend or settings[_CPU_BACKEND_SETTING],
    }

_litert_config_transition = transition(
    implementation = _litert_config_transition_impl,
    inputs = [
        _BUILD_INCLUDE_SETTING,
        _CPU_BACKEND_SETTING,
    ],
    outputs = [
        _BUILD_INCLUDE_SETTING,
        _CPU_BACKEND_SETTING,
    ],
)

_LITERT_CONFIG_ATTRS = {
    "build_include": attr.string(
        default = "",
        values = [
            "",
            "cpu_only",
            "gpu",
            "npu",
            "gpu,npu",
        ],
        doc = "Value for `//litert/build_common:build_include`. If empty, preserves the current build setting.",
    ),
    "cpu_backend": attr.string(
        default = "",
        values = [
            "",
            "selective",
            "builtin",
            "xnnpack",
        ],
        doc = "Value for `//litert/build_common:cpu_backend`. If empty, preserves the current build setting.",
    ),
}

def _litert_cc_library_rule_impl(ctx):
    return [
        cc_common.merge_cc_infos(
            direct_cc_infos = [dep[CcInfo] for dep in ctx.attr.deps],
        ),
        DefaultInfo(
            files = depset(transitive = [dep[DefaultInfo].files for dep in ctx.attr.deps]),
            runfiles = ctx.runfiles().merge_all([
                dep[DefaultInfo].default_runfiles
                for dep in ctx.attr.deps
            ]),
        ),
    ]

_litert_cc_library_rule = rule(
    implementation = _litert_cc_library_rule_impl,
    doc = """Transitions C++ dependencies to a specific LiteRT `build_include` and `cpu_backend` configuration.

Allows per-target configuration of LiteRT (e.g., `build_include = "cpu_only"` and
`cpu_backend = "selective"` or `"builtin"`) inside a `BUILD` file without passing
global command-line flags. Any setting left unspecified preserves the
current build configuration. Note: because C++ binary/test rules attach
implicit dependencies (such as `malloc`) in the binary's own configuration, use
`litert_cc_library` only when all linked libraries are static (e.g. `wasm_js_library`
or `linkstatic = 1` with `malloc = "//base:system_malloc"`). For general
`cc_binary` and `cc_test` targets, prefer `litert_cc_binary` / `litert_cc_test`
or `litert_configured_target` / `litert_configured_test`.""",
    attrs = {
        "deps": attr.label_list(
            cfg = _litert_config_transition,
            mandatory = True,
            providers = [CcInfo],
            doc = "C++ library targets to build under the configured LiteRT settings.",
        ),
    } | _LITERT_CONFIG_ATTRS,
)

def _litert_configured_target_impl(ctx):
    target = ctx.attr.target[0]
    default_info = target[DefaultInfo]
    original_executable = default_info.files_to_run.executable

    new_executable = ctx.actions.declare_file(ctx.attr.name)
    ctx.actions.symlink(
        output = new_executable,
        target_file = original_executable,
        is_executable = True,
    )

    files = depset([new_executable])
    runfiles = default_info.default_runfiles.merge(
        default_info.data_runfiles,
    ).merge(ctx.runfiles(files = [new_executable, original_executable]))

    providers = [
        DefaultInfo(
            files = files,
            runfiles = runfiles,
            executable = new_executable,
        ),
    ]

    if testing.ExecutionInfo in target:
        providers.append(target[testing.ExecutionInfo])
    if RunEnvironmentInfo in target:
        providers.append(target[RunEnvironmentInfo])
    providers.append(
        coverage_common.instrumented_files_info(
            ctx,
            dependency_attributes = ["target"],
        ),
    )

    return providers

_LITERT_CONFIGURED_TARGET_ATTRS = {
    "target": attr.label(
        allow_files = True,
        executable = True,
        mandatory = True,
        cfg = _litert_config_transition,
        doc = "The executable or test target to build under the configured LiteRT settings.",
    ),
} | _LITERT_CONFIG_ATTRS

litert_configured_target = rule(
    implementation = _litert_configured_target_impl,
    doc = "Builds an executable `target` with the specified LiteRT `build_include` and `cpu_backend` settings.",
    attrs = _LITERT_CONFIGURED_TARGET_ATTRS,
    executable = True,
)

litert_configured_test = rule(
    implementation = _litert_configured_target_impl,
    doc = "Builds and runs a test `target` with the specified LiteRT `build_include` and `cpu_backend` settings.",
    attrs = _LITERT_CONFIGURED_TARGET_ATTRS,
    executable = True,
    test = True,
)

####################################################################################################
# Size Tracking (WeightWatcher) Rules

# Linker flags that remove file padding introduced by page-aligned segment
# layout. With these flags the on-disk size of an ELF binary follows its code
# size byte-for-byte instead of stepping at page boundaries, which makes
# WeightWatcher deltas reflect real code size changes. Segment virtual
# addresses keep their page alignment (`-z max-page-size`), so the output still
# loads on 16 KB page devices; only the file layout differs from production.
_LITERT_SIZE_TRACKING_LINKOPTS = [
    "-Wl,-z,noseparate-code",
    "-Wl,--no-rosegment",
]

_LINKOPT_SETTING = "//command_line_option:linkopt"

def _litert_size_tracking_transition_impl(settings, _attr):
    linkopts = list(settings[_LINKOPT_SETTING])
    for opt in _LITERT_SIZE_TRACKING_LINKOPTS:
        if opt not in linkopts:
            linkopts.append(opt)
    return {_LINKOPT_SETTING: linkopts}

_litert_size_tracking_transition = transition(
    implementation = _litert_size_tracking_transition_impl,
    inputs = [_LINKOPT_SETTING],
    outputs = [_LINKOPT_SETTING],
)

def _litert_size_tracking_target_impl(ctx):
    target = ctx.attr.target[0]
    return [
        DefaultInfo(
            files = target[DefaultInfo].files,
            runfiles = target[DefaultInfo].default_runfiles,
        ),
    ]

litert_size_tracking_target = rule(
    implementation = _litert_size_tracking_target_impl,
    doc = """Builds `target` with size-tracking linker flags for WeightWatcher.

Forwards the output files of `target` (a `cc_binary`, `cc_shared_library`,
`litert_dynamic_lib`, or JNI library) built with `-z noseparate-code` and
`--no-rosegment` appended to `--linkopt`, so the measured file size does not
include page alignment padding. Only intended for size-tracking targets
registered in `litert.blueprint`; production artifacts keep the default
linker layout.""",
    attrs = {
        "target": attr.label(
            allow_files = True,
            mandatory = True,
            cfg = _litert_size_tracking_transition,
            doc = "The binary or shared library target whose size is tracked.",
        ),
    },
)

_BUILD_FOR_3P_SETTING = "//litert/build_common:build_for_3p"

def _litert_build_for_3p_transition_impl(_settings, _attr):
    return {_BUILD_FOR_3P_SETTING: True}

_litert_build_for_3p_transition = transition(
    implementation = _litert_build_for_3p_transition_impl,
    inputs = [],
    outputs = [_BUILD_FOR_3P_SETTING],
)

def _litert_build_for_3p_target_impl(ctx):
    target = ctx.attr.target[0]
    return [
        DefaultInfo(
            files = target[DefaultInfo].files,
            runfiles = target[DefaultInfo].default_runfiles,
        ),
    ]

litert_build_for_3p_target = rule(
    implementation = _litert_build_for_3p_target_impl,
    doc = """Builds `target` with `//litert/build_common:build_for_3p=True`.

Forwards the output files of `target` built in 3P release mode without requiring
`--define=BUILD_FOR_3P=1` on the command line.""",
    attrs = {
        "target": attr.label(
            allow_files = True,
            mandatory = True,
            cfg = _litert_build_for_3p_transition,
            doc = "The target to build in 3P release mode.",
        ),
    },
)

_COMMON_WRAPPER_ATTRS = [
    "testonly",
    "tags",
    "visibility",
    "target_compatible_with",
    "compatible_with",
    "restricted_to",
]

_TEST_WRAPPER_ATTRS = [
    "args",
    "env",
    "env_inherit",
    "flaky",
    "local",
    "shard_count",
    "size",
    "timeout",
]

def _litert_gen_selected_ops_impl(ctx):
    raw_output = ctx.actions.declare_file(ctx.label.name + "_raw.cc")
    tflite_path = Label("//tflite:op_resolver").package
    registry_hdr = (
        Label("//litert/tflite_support/op_resolver:selected_ops_registry").package +
        "/selected_ops_registry.h"
    )

    args = ctx.actions.args()
    args.add(raw_output, format = "--output_registration=%s")
    args.add("--tflite_path=%s" % tflite_path)
    args.add_joined(
        ctx.files.models,
        join_with = ",",
        format_joined = "--input_models=%s",
    )

    ctx.actions.run(
        outputs = [raw_output],
        inputs = ctx.files.models,
        arguments = [args],
        executable = ctx.executable._generate_op_registrations,
        mnemonic = "LiteRtOpRegistrationRaw",
        progress_message = "Generating raw selected ops for %s" % ctx.label,
        use_default_shell_env = True,
    )

    model_include = '#include "%s/model.h"' % tflite_path
    registry_include = '#include "%s"' % registry_hdr
    fn_sig = "void RegisterSelectedOps("
    ctx.actions.run_shell(
        outputs = [ctx.outputs.output],
        inputs = [raw_output],
        command = """
sed -e 's|{model_include}|{registry_include}|' \\
    -e 's|{fn_sig}|namespace {{ {fn_sig}|' \\
    "{src}" > "{dst}"
cat << 'EOF' >> "{dst}"
struct LiteRtSelectedOpsAutoRegister {{
  LiteRtSelectedOpsAutoRegister() {{
    ::litert::tflite_support::RegisterSelectedOpsCallback(&RegisterSelectedOps);
  }}
}} g_litert_selected_ops_auto_register;
}}  // namespace
EOF
""".format(
            model_include = model_include,
            registry_include = registry_include,
            fn_sig = fn_sig,
            src = raw_output.path,
            dst = ctx.outputs.output.path,
        ),
        mnemonic = "LiteRtOpRegistrationWrap",
        progress_message = "Wrapping selected ops for %s" % ctx.label,
    )

_litert_gen_selected_ops_rule = rule(
    implementation = _litert_gen_selected_ops_impl,
    attrs = {
        "models": attr.label_list(default = [], allow_files = True),
        "output": attr.output(mandatory = True),
        "_generate_op_registrations": attr.label(
            executable = True,
            default = Label("//tflite/tools:generate_op_registrations"),
            cfg = "exec",
        ),
    },
)

def _litert_selected_ops_lib(
        name,
        models,
        testonly = None,
        tags = None,
        compatible_with = None,
        target_compatible_with = None,
        restricted_to = None):
    gen_name = name + "_gen"
    out_file = name + ".cc"
    common_kwargs = {}
    if testonly != None:
        common_kwargs["testonly"] = testonly
    if tags != None:
        common_kwargs["tags"] = tags
    if compatible_with != None:
        common_kwargs["compatible_with"] = compatible_with
    if target_compatible_with != None:
        common_kwargs["target_compatible_with"] = target_compatible_with
    if restricted_to != None:
        common_kwargs["restricted_to"] = restricted_to

    _litert_gen_selected_ops_rule(
        name = gen_name,
        models = models,
        output = out_file,
        visibility = ["//visibility:private"],
        **common_kwargs
    )
    cc_library(
        name = name,
        srcs = [":" + gen_name],
        deps = [
            "//litert/tflite_support/op_resolver:selected_ops_registry",
            "//tflite:mutable_op_resolver",
            "//tflite:op_resolver",
            "//tflite/kernels:builtin_ops",
            "//tflite/schema:schema_fbs",
        ],
        alwayslink = 1,
        visibility = ["//visibility:private"],
        **common_kwargs
    )

def litert_cc_binary(
        name,
        build_include = None,
        cpu_backend = None,
        models = None,
        **kwargs):
    """Defines a `cc_binary` built with per-target LiteRT `build_include` and `cpu_backend` settings.

    Args:
      name: Name of the resulting binary target.
      build_include: Optional value for `build_include` (`"cpu_only"`, `"gpu"`, `"npu"`, `"gpu,npu"`).
        If omitted, preserves the current build setting.
      cpu_backend: Optional value for `cpu_backend` (`"selective"`, `"builtin"`, `"xnnpack"`).
        If omitted, preserves the current build setting.
      models: Optional list of `.tflite` model labels used to generate selective op
        registrations at build time and auto-register them at runtime.
      **kwargs: Keyword arguments forwarded to the underlying `cc_binary`.
    """
    outer_kwargs = {k: kwargs[k] for k in _COMMON_WRAPPER_ATTRS if k in kwargs}
    inner_kwargs = dict(kwargs)
    inner_kwargs["visibility"] = ["//visibility:private"]
    inner_tags = list(kwargs.get("tags", []))
    if "manual" not in inner_tags:
        inner_tags.append("manual")
    kwargs["tags"] = inner_tags
    inner_kwargs["tags"] = inner_tags

    if models:
        selected_ops_name = "_" + name + "_selected_ops"
        _litert_selected_ops_lib(
            name = selected_ops_name,
            models = models,
            testonly = kwargs.get("testonly"),
            tags = inner_tags,
            compatible_with = kwargs.get("compatible_with"),
            target_compatible_with = kwargs.get("target_compatible_with"),
            restricted_to = kwargs.get("restricted_to"),
        )
        append_rule_kwargs(inner_kwargs, deps = [":" + selected_ops_name])

    inner_name = "_" + name + "_litert_bin"
    cc_binary(
        name = inner_name,
        **inner_kwargs
    )
    litert_configured_target(
        name = name,
        target = ":" + inner_name,
        build_include = build_include or "",
        cpu_backend = cpu_backend or "",
        **outer_kwargs
    )

def litert_cc_test(
        name,
        build_include = None,
        cpu_backend = None,
        models = None,
        **kwargs):
    """Defines a `cc_test` built with per-target LiteRT `build_include` and `cpu_backend` settings.

    Args:
      name: Name of the resulting test target.
      build_include: Optional value for `build_include` (`"cpu_only"`, `"gpu"`, `"npu"`, `"gpu,npu"`).
        If omitted, preserves the current build setting.
      cpu_backend: Optional value for `cpu_backend` (`"selective"`, `"builtin"`, `"xnnpack"`).
        If omitted, preserves the current build setting.
      models: Optional list of `.tflite` model labels used to generate selective op
        registrations at build time and auto-register them at runtime.
      **kwargs: Keyword arguments forwarded to the underlying `cc_test`.
    """
    outer_kwargs = {
        k: kwargs[k]
        for k in _COMMON_WRAPPER_ATTRS + _TEST_WRAPPER_ATTRS
        if k in kwargs
    }
    inner_kwargs = dict(kwargs)
    inner_kwargs["visibility"] = ["//visibility:private"]
    inner_tags = list(kwargs.get("tags", []))
    if "manual" not in inner_tags:
        inner_tags.append("manual")
    kwargs["tags"] = inner_tags
    inner_kwargs["tags"] = inner_tags

    if models:
        selected_ops_name = "_" + name + "_selected_ops"
        _litert_selected_ops_lib(
            name = selected_ops_name,
            models = models,
            testonly = kwargs.get("testonly", True),
            tags = inner_tags,
            compatible_with = kwargs.get("compatible_with"),
            target_compatible_with = kwargs.get("target_compatible_with"),
            restricted_to = kwargs.get("restricted_to"),
        )
        append_rule_kwargs(inner_kwargs, deps = [":" + selected_ops_name])

    inner_name = "_" + name + "_litert_test"
    cc_test(
        name = inner_name,
        **inner_kwargs
    )
    litert_configured_test(
        name = name,
        target = ":" + inner_name,
        build_include = build_include or "",
        cpu_backend = cpu_backend or "",
        **outer_kwargs
    )

def litert_cc_library(
        name,
        build_include = None,
        cpu_backend = None,
        models = None,
        **kwargs):
    """Defines a `cc_library` built with per-target LiteRT settings.

    Can be used either to define a C++ library target directly (with `srcs`,
    `hdrs`, `deps`, etc.) whose dependencies are evaluated under the configured
    LiteRT settings, or as a transition proxy wrapping an existing list of
    `deps` (when `srcs` and `hdrs` are omitted).

    Args:
      name: Name of the resulting library target.
      build_include: Optional value for `build_include` (`"cpu_only"`, `"gpu"`, `"npu"`, `"gpu,npu"`).
        If omitted, preserves the current build setting.
      cpu_backend: Optional value for `cpu_backend` (`"selective"`, `"builtin"`, `"xnnpack"`).
        If omitted, preserves the current build setting.
      models: Optional list of `.tflite` model labels used to generate selective op
        registrations at build time and auto-register them at runtime.
      **kwargs: Keyword arguments forwarded to the underlying `cc_library`.
    """
    inner_tags = list(kwargs.get("tags", []))
    if "manual" not in inner_tags:
        inner_tags.append("manual")
    kwargs["tags"] = inner_tags

    if models:
        selected_ops_name = "_" + name + "_selected_ops"
        _litert_selected_ops_lib(
            name = selected_ops_name,
            models = models,
            testonly = kwargs.get("testonly"),
            tags = inner_tags,
            compatible_with = kwargs.get("compatible_with"),
            target_compatible_with = kwargs.get("target_compatible_with"),
            restricted_to = kwargs.get("restricted_to"),
        )
        append_rule_kwargs(kwargs, deps = [":" + selected_ops_name])

    if not build_include and not cpu_backend:
        cc_library(
            name = name,
            **kwargs
        )
        return

    if not kwargs.get("srcs") and not kwargs.get("hdrs"):
        _litert_cc_library_rule(
            name = name,
            build_include = build_include or "",
            cpu_backend = cpu_backend or "",
            **kwargs
        )
        return

    outer_kwargs = {k: kwargs[k] for k in _COMMON_WRAPPER_ATTRS if k in kwargs}
    inner_kwargs = dict(kwargs)
    inner_kwargs["visibility"] = ["//visibility:private"]
    inner_kwargs["tags"] = inner_tags

    inner_name = "_" + name + "_litert_lib"
    cc_library(
        name = inner_name,
        **inner_kwargs
    )
    _litert_cc_library_rule(
        name = name,
        deps = [":" + inner_name],
        build_include = build_include or "",
        cpu_backend = cpu_backend or "",
        **outer_kwargs
    )
