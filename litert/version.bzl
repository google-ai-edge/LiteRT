"""Contains the version of litert."""

# The next version of LiteRT.
# The minor version code should be bumped after every release.
LITERT_FULL_VERSION = "1.5.0"

# The next version of LiteRT V2.
#
# The patched version should be bumped after every release during
# alpha. Once leaving alpha, the version is 2.1.0.
LITERT_EXPERIMENTAL_VERSION = "2.5.0"

# The ai-edge-litert-sdk-<vendor> versions below must equal
# LITERT_EXPERIMENTAL_VERSION: the `ai-edge-litert` wheel pins its `npu-*`
# extras to `ai-edge-litert-sdk-<vendor>==<wheel version>`, and each SDK fetches
# `binaries/<its version>/litert_prebuilts.zip` at install time.

# The next version of LiteRT SDK for Qualcomm.
# It contains QAIRT 2.52.1.261105
LITERT_SDK_QUALCOMM_FULL_VERSION = LITERT_EXPERIMENTAL_VERSION

# The next version of LiteRT SDK for MediaTek version.
# It contains NeuroPilot 8.0.10 and 9.0.3 VERSION
LITERT_SDK_MEDIATEK_FULL_VERSION = LITERT_EXPERIMENTAL_VERSION

# The next version of LiteRT SDK for Google Tensor version.
# It contains Google Tensor ML SDK UNKNOWN VERSION
LITERT_SDK_GOOGLE_TENSOR_FULL_VERSION = LITERT_EXPERIMENTAL_VERSION

# The next version of LiteRT SDK for MediaTek version.
# The minor version code should be bumped after every release.
# It contains Exynos AI LiteCore 1.1.0 VERSION
LITERT_SDK_SAMSUNG_FULL_VERSION = "2.5.0"

# The next version of LiteRT SDK for Intel version.
LITERT_SDK_INTEL_FULL_VERSION = LITERT_EXPERIMENTAL_VERSION

# The next version of LiteRT SDK for Apple Core AI.
LITERT_SDK_APPLE_COREAI_FULL_VERSION = LITERT_EXPERIMENTAL_VERSION

# The `coreai-core` release that the Apple Core AI SDK requires: the version that
# LiteRT's Core AI AOT compiler supports (`SUPPORTED_SDK_VERSION` in
# litert/python/aot/vendors/apple_coreai/core/coreai_adapter.py, which
# coreai_adapter_test checks).
COREAI_CORE_VERSION = "1.0.0"

# The next version of LiteRT SDK for NVIDIA.
# It requires TensorRT-RTX 1.7.1.116 with CUDA 12.9 or CUDA 13.4.
LITERT_SDK_NVIDIA_FULL_VERSION = LITERT_EXPERIMENTAL_VERSION

# The next version of LiteRT Converter version.
# The minor version code should be bumped after every release.
LITERT_CONVERTER_VERSION = "0.7.0"

# The next version of LiteRT Compiler (standalone TF-free converter wheel).
LITERT_COMPILER_VERSION = "0.1.0"

# Minimum Android API / SDK level supported by the LiteRT runtime, APIs, and native libraries.
LITERT_ANDROID_NDK_MIN_SDK_VERSION = 24
