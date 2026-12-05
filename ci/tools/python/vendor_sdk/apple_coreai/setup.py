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
"""Apple Core AI SDK for AI Edge LiteRT.

This setup.py fetches LiteRT's Apple Core AI dispatch library at install time on
macOS arm64. On Linux x86_64 it installs no library, only Apple's `coreai-core`
Python SDK, which LiteRT's Core AI AOT compiler uses. Running Core AI models
needs
macOS 27 or later on Apple silicon.
"""

import platform
import sys

import setuptools
from setuptools.command.build_py import build_py as _build_py  # pylint: disable=g-importing-member

PACKAGE_NAME = '{{ PACKAGE_NAME }}'
PACKAGE_VERSION = '{{ PACKAGE_VERSION }}'

# Baked in at sdist-build time from COREAI_CORE_VERSION in litert/version.bzl
# (see BUILD.oss): the `coreai-core` release that LiteRT's Core AI AOT compiler
# supports. `coreai-core` has wheels for these hosts only.
_COREAI_CORE_VERSION = '{{ COREAI_CORE_VERSION }}'
_COREAI_CORE_HOSTS = (
    '(sys_platform == "darwin" and platform_machine == "arm64")'
    ' or (sys_platform == "linux" and platform_machine == "x86_64")'
)


def _download_litert_prebuilts(*unused_args):  # {{ LITERT_PREBUILTS_HELPER }}
  raise NotImplementedError


def _prebuilt_members() -> dict[str, str]:
  """Returns the LiteRT Apple Core AI prebuilt files needed for this host."""
  if sys.platform == 'darwin' and platform.machine() == 'arm64':
    return {
        'macos_arm64/libLiteRtDispatch_AppleCoreAI.dylib': (
            'ai_edge_litert_sdk_apple_coreai/vendors/apple_coreai/dispatch/libLiteRtDispatch_AppleCoreAI.dylib'
        ),
    }
  return {}


class CustomBuildPy(_build_py):
  """Fetches LiteRT's Apple Core AI dispatch library as part of build_py."""

  def run(self):
    print('Preparing Apple Core AI SDK...')
    _download_litert_prebuilts(PACKAGE_VERSION, _prebuilt_members())
    super().run()


setuptools.setup(
    name=PACKAGE_NAME.replace('_', '-'),
    version=PACKAGE_VERSION,
    description='Apple Core AI SDK for AI Edge LiteRT',
    long_description='Apple Core AI SDK for AI Edge LiteRT.',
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
    packages=['ai_edge_litert_sdk_apple_coreai'],
    package_dir={
        'ai_edge_litert_sdk_apple_coreai': 'ai_edge_litert_sdk_apple_coreai'
    },
    # Like `coreai-core`, needs Python 3.11+.
    python_requires='>=3.11',
    install_requires=[
        f'coreai-core=={_COREAI_CORE_VERSION}; {_COREAI_CORE_HOSTS}'
    ],
    cmdclass={
        'build_py': CustomBuildPy,
    },
    zip_safe=False,
)
