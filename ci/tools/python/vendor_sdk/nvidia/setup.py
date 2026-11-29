# Copyright 2026 The AI Edge LiteRT Authors.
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
# ==============================================================================
"""NVIDIA TensorRT-RTX SDK for AI Edge LiteRT.

This setup.py fetches LiteRT's compiler plugin and dispatch library for NVIDIA
TensorRT-RTX at install time. The CUDA runtime and TensorRT-RTX libraries that
they load come from NVIDIA's PyPI packages, which this package requires. The
NVIDIA GPU driver remains a user-installed prerequisite.
"""

import platform
import sys

import setuptools
from setuptools.command.build_py import build_py as _build_py  # pylint: disable=g-importing-member

PACKAGE_NAME = '{{ PACKAGE_NAME }}'
PACKAGE_VERSION = '{{ PACKAGE_VERSION }}'

IS_LINUX = sys.platform == 'linux'
IS_WINDOWS = sys.platform == 'win32'

# NVIDIA's PyPI packages with the TensorRT-RTX and CUDA runtime libraries.
# LiteRT's NVIDIA libraries are built with CUDA 12 for Linux x86_64 and Windows
# x86_64, and with CUDA 13 for Windows ARM64.
_CUDA_12_HOSTS = (
    '(sys_platform == "linux" and platform_machine == "x86_64")'
    ' or (sys_platform == "win32" and platform_machine == "AMD64")'
)
_CUDA_13_HOSTS = 'sys_platform == "win32" and platform_machine == "ARM64"'
_INSTALL_REQUIRES = [
    f'tensorrt-rtx-cu12-libs==1.7.1.116; {_CUDA_12_HOSTS}',
    f'nvidia-cuda-runtime-cu12==12.9.79; {_CUDA_12_HOSTS}',
    f'tensorrt-rtx-cu13-libs==1.7.1.116; {_CUDA_13_HOSTS}',
    f'nvidia-cuda-runtime==13.4.92; {_CUDA_13_HOSTS}',
]


def _download_litert_prebuilts(*unused_args):  # {{ LITERT_PREBUILTS_HELPER }}
  raise NotImplementedError


def _prebuilt_members() -> dict[str, str]:
  """Returns the LiteRT NVIDIA prebuilt files needed for the current host."""
  machine = platform.machine()
  if IS_LINUX and machine == 'x86_64':
    return {
        'linux_x86_64/libLiteRtCompilerPlugin_Nvidia.so': (
            'ai_edge_litert_sdk_nvidia/vendors/nvidia/libLiteRtCompilerPlugin_Nvidia.so'
        ),
        'linux_x86_64/libLiteRtDispatch_Nvidia.so': (
            'ai_edge_litert_sdk_nvidia/vendors/nvidia/libLiteRtDispatch_Nvidia.so'
        ),
    }
  if IS_WINDOWS and machine == 'AMD64':
    return {
        'windows_x86_64/libLiteRtCompilerPlugin_Nvidia.so': (
            'ai_edge_litert_sdk_nvidia/vendors/nvidia/libLiteRtCompilerPlugin_Nvidia.so'
        ),
        'windows_x86_64/libLiteRtDispatch_Nvidia.so': (
            'ai_edge_litert_sdk_nvidia/vendors/nvidia/libLiteRtDispatch_Nvidia.so'
        ),
    }
  if IS_WINDOWS and machine == 'ARM64':
    return {
        'windows_arm64/libLiteRtCompilerPlugin_Nvidia.so': (
            'ai_edge_litert_sdk_nvidia/vendors/nvidia/libLiteRtCompilerPlugin_Nvidia.so'
        ),
        'windows_arm64/libLiteRtDispatch_Nvidia.so': (
            'ai_edge_litert_sdk_nvidia/vendors/nvidia/libLiteRtDispatch_Nvidia.so'
        ),
    }
  return {}


class CustomBuildPy(_build_py):
  """Fetches LiteRT's NVIDIA libraries as part of build_py."""

  def run(self):
    print('Preparing NVIDIA TensorRT-RTX SDK...')
    _download_litert_prebuilts(PACKAGE_VERSION, _prebuilt_members())
    super().run()


setuptools.setup(
    name=PACKAGE_NAME.replace('_', '-'),
    version=PACKAGE_VERSION,
    description='NVIDIA TensorRT-RTX SDK for AI Edge LiteRT',
    long_description='NVIDIA TensorRT-RTX SDK for AI Edge LiteRT.',
    long_description_content_type='text/markdown',
    url='https://developers.google.com/edge/litert',
    author='Google AI Edge Authors',
    author_email='packages@tensorflow.org',
    license='Apache 2.0',
    include_package_data=True,
    has_ext_modules=lambda: True,
    keywords='litert tflite tensorflow tensor machine learning',
    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'Intended Audience :: Developers',
        'Intended Audience :: Education',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: Apache Software License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
        'Programming Language :: Python :: 3.14',
        'Topic :: Scientific/Engineering',
        'Topic :: Scientific/Engineering :: Mathematics',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development',
        'Topic :: Software Development :: Libraries',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    packages=['ai_edge_litert_sdk_nvidia'],
    package_dir={'ai_edge_litert_sdk_nvidia': 'ai_edge_litert_sdk_nvidia'},
    python_requires='>=3.10',
    install_requires=_INSTALL_REQUIRES,
    cmdclass={
        'build_py': CustomBuildPy,
    },
    zip_safe=False,
)
