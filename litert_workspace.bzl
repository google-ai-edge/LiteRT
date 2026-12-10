# Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LiteRT external dependencies initialization."""

load("//third_party:repo.bzl", "tf_http_archive", "tf_mirror_urls")

def litert_workspace():
    """Declares all external repositories directly required by LiteRT and TFLite."""

    # Abseil C++
    tf_http_archive(
        name = "com_google_absl",
        sha256 = "6e1aee535473414164bf83e4ebc40240dec71a4701f8a642d906e95bea1aea0c",
        strip_prefix = "abseil-cpp-20260526.0",
        urls = tf_mirror_urls("https://github.com/abseil/abseil-cpp/archive/20260526.0.tar.gz"),
        patch_file = [
            "//third_party/absl:btree.patch",
            "//third_party/absl:build_dll.patch",
            "//third_party/absl:endian.patch",
            "//third_party/absl:raw_hash_set.patch",
            "//third_party/absl:source_location.patch",
        ],
        repo_mapping = {
            "@google_benchmark": "@com_google_benchmark",
            "@googletest": "@com_google_googletest",
        },
    )

    # FlatBuffers
    tf_http_archive(
        name = "flatbuffers",
        strip_prefix = "flatbuffers-25.9.23",
        sha256 = "9102253214dea6ae10c2ac966ea1ed2155d22202390b532d1dea64935c518ada",
        urls = tf_mirror_urls("https://github.com/google/flatbuffers/archive/v25.9.23.tar.gz"),
        build_file = "//third_party/flatbuffers:flatbuffers.BUILD",
        system_build_file = "//third_party/flatbuffers:system.BUILD",
        link_files = {
            "//third_party/flatbuffers:build_defs.bzl": "build_defs.bzl",
        },
    )

    # Googletest
    tf_http_archive(
        name = "com_google_googletest",
        sha256 = "a4cb11930215b071168811982dfbebc82a2bb0f90db0e8713245931eb742ea46",
        strip_prefix = "googletest-d72f9c8aea6817cdf1ca0ac10887f328de7f3da2",
        patch_file = ["//third_party/googletest:googletest.patch"],
        urls = tf_mirror_urls("https://github.com/google/googletest/archive/d72f9c8aea6817cdf1ca0ac10887f328de7f3da29.zip"),
        repo_mapping = {
            "@abseil-cpp": "@com_google_absl",
            "@re2": "@com_googlesource_code_re2",
        },
    )

    # Protobuf
    # TODO: Upgrade protobuf to 34.1+ once protobuf.patch and pybind11_protobuf are updated.
    tf_http_archive(
        name = "com_google_protobuf",
        patch_file = [
            "//third_party/protobuf:protobuf.patch",
            "//third_party/protobuf:protobuf_arena.patch",
        ],
        sha256 = "6e09bbc950ba60c3a7b30280210cd285af8d7d8ed5e0a6ed101c72aff22e8d88",
        strip_prefix = "protobuf-6.31.1",
        urls = tf_mirror_urls("https://github.com/protocolbuffers/protobuf/archive/refs/tags/v6.31.1.zip"),
        repo_mapping = {
            "@abseil-cpp": "@com_google_absl",
            "@protobuf_pip_deps": "@pypi",
        },
    )

    # XNNPACK
    tf_http_archive(
        name = "XNNPACK",
        sha256 = "ff6846e02e5074bd777f08ab8423e75d0e0377ced1f7bf676cb3747d666188b2",
        strip_prefix = "XNNPACK-01764f044c3926d58dd61b51cbb6597539b689e6",
        urls = tf_mirror_urls("https://github.com/google/XNNPACK/archive/01764f044c3926d58dd61b51cbb6597539b689e6.zip"),
    )

    # KleidiAI (XNNPACK dependency)
    tf_http_archive(
        name = "KleidiAI",
        sha256 = "0119fa3e386c27a10c8b4bb5673eec1c4e32a1c09943e8d84cdda2c6660fb79c",
        strip_prefix = "kleidiai-0ec849c4ee7eecc8e79e6808d20bcdd10e8d137f",
        urls = tf_mirror_urls("https://gitlab.arm.com/kleidi/kleidiai/-/archive/0ec849c4ee7eecc8e79e6808d20bcdd10e8d137f/kleidiai-0ec849c4ee7eecc8e79e6808d20bcdd10e8d137f.zip"),
    )

    # FXdiv
    tf_http_archive(
        name = "FXdiv",
        sha256 = "ab7dfb08829bee33dca38405d647868fb214ac685e379ec7ef2bebcd234cd44d",
        strip_prefix = "FXdiv-b408327ac2a15ec3e43352421954f5b1967701d1",
        urls = tf_mirror_urls("https://github.com/Maratyszcza/FXdiv/archive/b408327ac2a15ec3e43352421954f5b1967701d1.zip"),
    )

    # pthreadpool
    tf_http_archive(
        name = "pthreadpool",
        sha256 = "6b6b7b72541624fc11b063dd549ed4cd55af63ca0af4945315a9097891280172",
        strip_prefix = "pthreadpool-29d52fac2d329118e0223a9348c5ca761bceda5e",
        urls = tf_mirror_urls("https://github.com/google/pthreadpool/archive/29d52fac2d329118e0223a9348c5ca761bceda5e.zip"),
    )

    # Slinky (XNNPACK dependency)
    tf_http_archive(
        name = "slinky",
        sha256 = "066d6f62a2a6d8eeff6ea75c88aa1d3dc63b754342083e139534133416e9a979",
        strip_prefix = "slinky-713283a0e7c9968e15b33df80feba7337cb19de1",
        urls = tf_mirror_urls("https://github.com/dsharlet/slinky/archive/713283a0e7c9968e15b33df80feba7337cb19de1.zip"),
    )

    # cpuinfo
    tf_http_archive(
        name = "cpuinfo",
        # Needed to build cpuinfo with MSVC for Windows ARM64.
        patch_file = ["//third_party/cpuinfo:cpuinfo_windows_arm64_msvc.patch"],
        sha256 = "60f758240032413a31d288e7c76e8a3a81e869c8d6ce05869ad799b33e7b0a63",
        strip_prefix = "cpuinfo-783a616b2197d7e48d6507210d1d0009fbf1f590",
        urls = tf_mirror_urls("https://github.com/pytorch/cpuinfo/archive/783a616b2197d7e48d6507210d1d0009fbf1f590.zip"),
    )

    # Eigen
    tf_http_archive(
        name = "eigen_archive",
        build_file = "//third_party/eigen3:eigen_archive.BUILD",
        sha256 = "35c6126e246585d9cf6600b65471582c2701aae64b784a6fd19168a90cfc841e",
        strip_prefix = "eigen-ea13a98decd497a8c5588fb5de71b57bcf10d864",
        urls = tf_mirror_urls("https://gitlab.com/libeigen/eigen/-/archive/ea13a98decd497a8c5588fb5de71b57bcf10d864/eigen-ea13a98decd497a8c5588fb5de71b57bcf10d864.tar.gz"),
    )

    # Ruy
    tf_http_archive(
        name = "ruy",
        # LINT.IfChange
        sha256 = "64a001a81c05743736ed8695edd521c6093519ef2edb6635ffa142e827cfb86b",
        strip_prefix = "ruy-2af88863614a8298689cc52b1a47b3fcad7be835",
        urls = tf_mirror_urls("https://github.com/google/ruy/archive/2af88863614a8298689cc52b1a47b3fcad7be835.zip"),
        # LINT.ThenChange(../../../tensorflow/lite/tools/cmake/modules/ruy.cmake)
        build_file = "//third_party/ruy:ruy.BUILD",
        patch_file = ["//third_party/ruy:ruy.patch"],
    )

    # Gemmlowp
    tf_http_archive(
        name = "gemmlowp",
        sha256 = "7dc418717c8456473fac4ff2288b71057e3dcb72894524c734a4362cdb51fa8b",
        strip_prefix = "gemmlowp-16e8662c34917be0065110bfcd9cc27d30f52fdf",
        urls = tf_mirror_urls("https://github.com/google/gemmlowp/archive/16e8662c34917be0065110bfcd9cc27d30f52fdf.zip"),
    )

    # Farmhash
    tf_http_archive(
        name = "farmhash_archive",
        build_file = "//third_party/farmhash:farmhash.BUILD",
        sha256 = "18392cf0736e1d62ecbb8d695c31496b6507859e8c75541d7ad0ba092dc52115",
        strip_prefix = "farmhash-0d859a811870d10f53a594927d0d0b97573ad06d",
        urls = tf_mirror_urls("https://github.com/google/farmhash/archive/0d859a811870d10f53a594927d0d0b97573ad06d.tar.gz"),
    )

    # FFT2D
    tf_http_archive(
        name = "fft2d",
        build_file = "//third_party/fft2d:fft2d.BUILD",
        sha256 = "5f4dabc2ae21e1f537425d58a49cdca1c49ea11db0d6271e2a4b27e9697548eb",
        strip_prefix = "OouraFFT-1.0",
        urls = tf_mirror_urls("https://github.com/petewarden/OouraFFT/archive/v1.0.tar.gz"),
    )

    # ARM NEON 2 x86 SSE
    tf_http_archive(
        name = "arm_neon_2_x86_sse",
        build_file = "//third_party/arm_neon_2_x86_sse:arm_neon_2_x86_sse.BUILD",
        sha256 = "019fbc7ec25860070a1d90e12686fc160cfb33e22aa063c80f52b363f1361e9d",
        strip_prefix = "ARM_NEON_2_x86_SSE-a15b489e1222b2087007546b4912e21293ea86ff",
        urls = tf_mirror_urls("https://github.com/intel/ARM_NEON_2_x86_SSE/archive/a15b489e1222b2087007546b4912e21293ea86ff.tar.gz"),
    )

    # OpenCL Headers
    tf_http_archive(
        name = "opencl_headers",
        strip_prefix = "OpenCL-Headers-dcd5bede6859d26833cd85f0d6bbcee7382dc9b3",
        sha256 = "ca8090359654e94f2c41e946b7e9d826253d795ae809ce7c83a7d3c859624693",
        urls = tf_mirror_urls("https://github.com/KhronosGroup/OpenCL-Headers/archive/dcd5bede6859d26833cd85f0d6bbcee7382dc9b3.tar.gz"),
        build_file = "//third_party/opencl_headers:opencl_headers.BUILD",
    )

    # Skylib
    tf_http_archive(
        name = "bazel_skylib",
        sha256 = "3b5b49006181f5f8ff626ef8ddceaa95e9bb8ad294f7b5d7b11ea9f7ddaf8c59",
        urls = tf_mirror_urls(
            "https://github.com/bazelbuild/bazel-skylib/releases/download/1.9.0/bazel-skylib-1.9.0.tar.gz",
        ),
    )

    # Rules CC
    tf_http_archive(
        name = "rules_cc",
        sha256 = "bd7124a844d0403b4b353bcea34d6c8b2ba88dc26881c26c9ee668da89b71846",
        strip_prefix = "rules_cc-0.2.25",
        urls = tf_mirror_urls(
            "https://github.com/bazelbuild/rules_cc/releases/download/0.2.25/rules_cc-0.2.25.tar.gz",
        ),
    )

    # Rules License
    tf_http_archive(
        name = "rules_license",
        urls = tf_mirror_urls(
            "https://github.com/bazelbuild/rules_license/releases/download/0.0.7/rules_license-0.0.7.tar.gz",
        ),
        sha256 = "4531deccb913639c30e5c7512a054d5d875698daeb75d8cf90f284375fe7c360",
    )

    # Rules Pkg
    tf_http_archive(
        name = "rules_pkg",
        urls = tf_mirror_urls(
            "https://github.com/bazelbuild/rules_pkg/releases/download/0.7.1/rules_pkg-0.7.1.tar.gz",
        ),
        sha256 = "451e08a4d78988c06fa3f9306ec813b836b1d076d0f055595444ba4ff22b867f",
    )

    # Rules ML Toolchain
    tf_http_archive(
        name = "rules_ml_toolchain",
        sha256 = "3b05687842427041c65d1bc2f4aeda3a3079557120f5be8c34690087a88c5de5",
        strip_prefix = "rules_ml_toolchain-2eddbc595cc0bbe650c2640204f66b14f015f1a8",
        urls = tf_mirror_urls(
            "https://github.com/google-ml-infra/rules_ml_toolchain/archive/2eddbc595cc0bbe650c2640204f66b14f015f1a8.tar.gz",
        ),
    )

    # Rules JVM External
    tf_http_archive(
        name = "rules_jvm_external",
        strip_prefix = "rules_jvm_external-4.3",
        sha256 = "6274687f6fc5783b589f56a2f1ed60de3ce1f99bc4e8f9edef3de43bdf7c6e74",
        urls = tf_mirror_urls("https://github.com/bazelbuild/rules_jvm_external/archive/4.3.zip"),
    )

    # Rules Java
    tf_http_archive(
        name = "rules_java",
        urls = tf_mirror_urls(
            "https://github.com/bazelbuild/rules_java/releases/download/8.7.0/rules_java-8.7.0.tar.gz",
        ),
        sha256 = "5449ed36d61269579dd9f4b0e532cd131840f285b389b3795ae8b4d717387dd8",
    )

    # Rules Proto
    tf_http_archive(
        name = "rules_proto",
        sha256 = "14a225870ab4e91869652cfd69ef2028277fc1dc4910d65d353b62d6e0ae21f4",
        strip_prefix = "rules_proto-7.1.0",
        urls = tf_mirror_urls(
            "https://github.com/bazelbuild/rules_proto/archive/refs/tags/7.1.0.tar.gz",
        ),
    )

    # Rules Android
    tf_http_archive(
        name = "build_bazel_rules_android",
        sha256 = "cd06d15dd8bb59926e4d65f9003bfc20f9da4b2519985c27e190cddc8b7a7806",
        strip_prefix = "rules_android-0.1.1",
        urls = tf_mirror_urls("https://github.com/bazelbuild/rules_android/archive/v0.1.1.zip"),
    )

    # Rules Android NDK
    tf_http_archive(
        name = "rules_android_ndk",
        sha256 = "0ab5ddae72dff0dfae92a31a0704d4543e818e360786e44d2093a6b8ff5e8fda",
        strip_prefix = "rules_android_ndk-461e8c99b7f06bc86a15317505d48fc0decd7dcc",
        urls = tf_mirror_urls("https://github.com/bazelbuild/rules_android_ndk/archive/461e8c99b7f06bc86a15317505d48fc0decd7dcc.zip"),
    )

    # pybind11
    tf_http_archive(
        name = "pybind11",
        build_file = "//third_party/pybind11:pybind11.BUILD",
        sha256 = "e08cb87f4773da97fa7b5f035de8763abc656d87d5773e62f6da0587d1f0ec20",
        strip_prefix = "pybind11-2.13.6",
        urls = tf_mirror_urls("https://github.com/pybind/pybind11/archive/v2.13.6.tar.gz"),
    )

    # pybind11_bazel
    tf_http_archive(
        name = "pybind11_bazel",
        sha256 = "cae680670bfa6e82703c03f2a3c995408cdcbf43616d7bdd198ef45d3c327731",
        strip_prefix = "pybind11_bazel-2.13.6",
        urls = tf_mirror_urls("https://github.com/pybind/pybind11_bazel/archive/v2.13.6.tar.gz"),
    )

    # pybind11_abseil
    tf_http_archive(
        name = "pybind11_abseil",
        patch_file = ["//third_party/pybind11_abseil:remove_license.patch"],
        sha256 = "c6d0c6784e4d5681919731f1fa86e0b7cd010e770115bdb3a0285b3939ef2394",
        strip_prefix = "pybind11_abseil-13d4f99d5309df3d5afa80fe2ae332d7a2a64c6b",
        urls = tf_mirror_urls("https://github.com/pybind/pybind11_abseil/archive/13d4f99d5309df3d5afa80fe2ae332d7a2a64c6b.tar.gz"),
    )

    # pybind11_protobuf
    tf_http_archive(
        name = "pybind11_protobuf",
        sha256 = "3cf7bf0f23954c5ce6c37f0a215f506efa3035ca06e3b390d67f4cbe684dce23",
        strip_prefix = "pybind11_protobuf-f02a2b7653bc50eb5119d125842a3870db95d251",
        urls = tf_mirror_urls("https://github.com/pybind/pybind11_protobuf/archive/f02a2b7653bc50eb5119d125842a3870db95d251.zip"),
    )

    # nlohmann_json
    tf_http_archive(
        name = "com_github_nlohmann_json",
        sha256 = "34660b5e9a407195d55e8da705ed26cc6d175ce5a6b1fb957e701fb4d5b04022",
        strip_prefix = "json-3.12.0",
        urls = tf_mirror_urls("https://github.com/nlohmann/json/archive/v3.12.0.zip"),
    )

    # llama.cpp (ggml/GGUF parser for LiteRT Tensor API models)
    tf_http_archive(
        name = "llama_cpp",
        build_file = "//third_party/llama_cpp:llama_cpp.BUILD",
        sha256 = "ae8556670b17c25931cd39eb7c95617650eaf6091bbcff206750583ddde1acb4",
        strip_prefix = "llama.cpp-b1b770d90d94cad9e9ea5b993bdbc383a522fb28",
        urls = tf_mirror_urls(
            "https://github.com/ggml-org/llama.cpp/archive/b1b770d90d94cad9e9ea5b993bdbc383a522fb28.tar.gz",
        ),
    )
