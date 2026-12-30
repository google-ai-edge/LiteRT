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

"""Repository rules for the NVIDIA SDKs that LiteRT's NVIDIA libraries build against.

Each repository is the SDK that its environment variable names (CUDA_HOME,
TENSORRT_RTX_ROOT). When the variable is not set, the repository is a download
of the pinned SDK, on the platforms that have one. The pinned versions are the
ones of NVIDIA's PyPI packages that the libraries load at run time: CUDA 12.9
and TensorRT-RTX 1.7.1.116 for x86_64, CUDA 13.4 and the same TensorRT-RTX for
Windows ARM64.
"""

# Names the platform to download the SDKs for when it is not the host's:
# --config=cross_compile_windows_arm64 sets it to windows_arm64.
_PLATFORM_ENV = "LITERT_NVIDIA_SDK_PLATFORM"

_CUDA_URL = "https://developer.download.nvidia.com/compute/cuda/redist"
_TENSORRT_RTX_URL = "https://developer.nvidia.com/downloads/trt/rtx_sdk/secure/1.7"

def _cuda_archive(component, platform, version, sha256):
    """An archive of NVIDIA's CUDA redistributables, as "<URL> <SHA-256> <directory to strip>"."""
    name = "%s-%s-%s-archive" % (component, platform, version)
    extension = "zip" if platform.startswith("windows") else "tar.xz"
    return "%s/%s/%s/%s.%s %s %s" % (_CUDA_URL, component, platform, name, extension, sha256, name)

def _tensorrt_rtx_archive(file_name, sha256):
    """A TensorRT-RTX SDK archive, as "<URL> <SHA-256> <directory to strip>"."""
    return "%s/%s %s TensorRT-RTX-1.7.1.116" % (_TENSORRT_RTX_URL, file_name, sha256)

# The compiler, runtime, C++ core libraries, and (on Linux x86_64) NVTX3 headers
# of the CUDA toolkit, by platform. The Windows ARM64 toolkit is the one for
# cross-compiling on an x86_64 host: the x86_64 compiler with the ARM64 runtime.
_CUDA_ARCHIVES = {
    "linux_x86_64": [
        _cuda_archive("cuda_nvcc", "linux-x86_64", "12.9.86", "7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35"),
        _cuda_archive("cuda_cudart", "linux-x86_64", "12.9.79", "1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99"),
        _cuda_archive("cuda_cccl", "linux-x86_64", "12.9.27", "8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa"),
        _cuda_archive("cuda_nvtx", "linux-x86_64", "12.9.79", "819bc39192955e6ba2067de39b85f30e157de462945e54b12bfdeda429d793fb"),
    ],
    "windows_x86_64": [
        _cuda_archive("cuda_nvcc", "windows-x86_64", "12.9.86", "227b109663b5e57d2718bcabb24a4ba0d9d4e52d958e327dc476f7c28691be85"),
        _cuda_archive("cuda_cudart", "windows-x86_64", "12.9.79", "179e9c43b0735ffe67207b3da556eb5a0c50f3047961882b7657d3b822d34ef8"),
        _cuda_archive("cuda_cccl", "windows-x86_64", "12.9.27", "17aaa7c6b8f94a417d8f3261780b7e34b9cbdfab7513bce86768623b06aa28b5"),
    ],
    "windows_arm64": [
        _cuda_archive("cuda_nvcc", "windows-x86_64", "13.4.92", "23950047aa5405993129a982a99924b4e6d5eb9bc312300030f3afd9b3b49ea4"),
        _cuda_archive("libnvvm", "windows-x86_64", "13.4.92", "64fa39ad6332d6c40a02115d64827272f6befbc86e50568254f44d37d924e10b"),
        _cuda_archive("cuda_crt", "windows-x86_64", "13.4.92", "a38e3aa75e259128a1c7fb46e706182e4babca407cd3f3c447d21ab7fb14c7fd"),
        _cuda_archive("cccl", "windows-x86_64", "13.3.4.3.1", "17d0ca1592c0dfc974a5fc39f470a6b7bae40da239e3e19bd0752017735acbca"),
        _cuda_archive("cuda_cudart", "windows-arm64", "13.4.92", "d3cec2717ba3c2c714c5869a5374365d087c698d87c0ddd3bd41715447112891"),
    ],
}

_TENSORRT_RTX_ARCHIVES = {
    "linux_x86_64": [
        _tensorrt_rtx_archive("tensorrt-rtx-1.7.1.116-linux-x86_64-cuda-12.9-release-external.tar.zst", "ee422b2c804b370c08b1e7042b7719110f85f0dda3ebe29e9426a19df539964a"),
    ],
    "windows_x86_64": [
        _tensorrt_rtx_archive("tensorrt-rtx-1.7.1.116-windows-amd64-cuda-12.9-release-external.zip", "f43c6278b86acce5537f6c24341c97598e5dc6d76fc08a3786b9f423185ac69b"),
    ],
    "windows_arm64": [
        _tensorrt_rtx_archive("tensorrt-rtx-1.7.1.116-windows-arm64-cuda-13.4-release-external.zip", "71c7ae38ec0740d38be4ae33c2c8f7f1f7c73f838e3efe864a3dc6c3d2186c24"),
    ],
}

def _sdk_platform(repository_ctx):
    """Returns the platform to download the SDK for, or None if the host has no download."""
    platform = repository_ctx.os.environ.get(_PLATFORM_ENV)
    if platform:
        return platform
    if repository_ctx.os.arch not in ("amd64", "x86_64"):
        return None
    os_name = repository_ctx.os.name.lower()
    if "windows" in os_name:
        return "windows_x86_64"
    if "linux" in os_name:
        return "linux_x86_64"
    return None

def _link_local_sdk(repository_ctx, root):
    root_path = repository_ctx.path(root)
    if not root_path.exists:
        fail("SDK root does not exist: %s" % root)
    directories = list(repository_ctx.attr.directories)
    if repository_ctx.attr.env_var == "CUDA_HOME":
        directories.append("lib" if "windows" in repository_ctx.os.name.lower() else "lib64")
    elif "windows" in repository_ctx.os.name.lower():
        directories.append("bin")
    for directory in directories:
        source = root_path.get_child(directory)
        if not source.exists:
            fail("SDK directory does not exist: %s" % source)
        repository_ctx.symlink(source, directory)

def _download_sdk(repository_ctx, archives):
    for archive in archives:
        url, sha256, strip_prefix = archive.split(" ")
        repository_ctx.download_and_extract(
            url = url,
            sha256 = sha256,
            stripPrefix = strip_prefix,
        )

    # The Linux archives of the CUDA toolkit hold its libraries in lib, and an
    # installed toolkit holds them in lib64.
    if repository_ctx.attr.env_var == "CUDA_HOME" and not repository_ctx.path("lib64").exists:
        if "windows" not in repository_ctx.os.name.lower():
            repository_ctx.symlink("lib", "lib64")

def _nvidia_sdk_repository_impl(repository_ctx):
    root = repository_ctx.os.environ.get(repository_ctx.attr.env_var)
    archives = repository_ctx.attr.archives.get(_sdk_platform(repository_ctx) or "")
    if not root and not archives:
        root = repository_ctx.attr.default_root
    if root:
        _link_local_sdk(repository_ctx, root)
    elif archives:
        _download_sdk(repository_ctx, archives)
    else:
        fail("Set %s to the SDK root" % repository_ctx.attr.env_var)
    repository_ctx.symlink(repository_ctx.path(repository_ctx.attr.build_file), "BUILD.bazel")

_nvidia_sdk_repository = repository_rule(
    implementation = _nvidia_sdk_repository_impl,
    attrs = {
        "archives": attr.string_list_dict(mandatory = True),
        "build_file": attr.label(allow_single_file = True, mandatory = True),
        "default_root": attr.string(),
        "directories": attr.string_list(mandatory = True),
        "env_var": attr.string(mandatory = True),
    },
    environ = ["CUDA_HOME", "TENSORRT_RTX_ROOT", _PLATFORM_ENV],
)

def local_cuda_repository(name):
    _nvidia_sdk_repository(
        name = name,
        archives = _CUDA_ARCHIVES,
        build_file = Label("//third_party/nvidia_cuda:cuda.BUILD"),
        default_root = "/usr/local/cuda",
        directories = ["bin", "include", "nvvm"],
        env_var = "CUDA_HOME",
    )

def local_tensorrt_rtx_repository(name):
    _nvidia_sdk_repository(
        name = name,
        archives = _TENSORRT_RTX_ARCHIVES,
        build_file = Label("//third_party/nvidia_tensorrt_rtx:tensorrt_rtx.BUILD"),
        directories = ["include", "lib"],
        env_var = "TENSORRT_RTX_ROOT",
    )
