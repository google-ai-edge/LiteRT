# Copyright 2024 The AI Edge LiteRT Authors.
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
"""LiteRT is for mobile and embedded devices.

LiteRT is the official solution for running machine learning models on mobile
and embedded devices. It enables on-device machine learning inference with low
latency and a small binary size on Android, iOS, and other operating systems.
"""

import os
import stat
import sys

import setuptools
from setuptools.command.build_py import build_py as _build_py  # pylint: disable=g-importing-member

PACKAGE_NAME = os.environ['PROJECT_NAME']
PACKAGE_VERSION = os.environ['PACKAGE_VERSION']
DOCLINES = (__doc__ or '').split('\n')
_SDK_SUFFIX = '-nightly' if PACKAGE_NAME.endswith('_nightly') else ''


def _sdk_req(vendor: str, marker: str = '') -> str:
  req = f'ai-edge-litert-sdk-{vendor}{_SDK_SUFFIX}=={PACKAGE_VERSION}'
  return f'{req}; {marker}' if marker else req


EXECUTABLE_FILENAMES = [
    'tools/apply_plugin_main.exe'
    if sys.platform == 'win32'
    else 'tools/apply_plugin_main',
]


# Import prefixes of the exported sources and their replacements in the package.
_IMPORT_REPLACEMENTS = (
    ('from litert.python', 'from ai_edge_litert'),
    # The Apple CoreAI AOT compiler's modules outside litert/python/ (see
    # wheel_builder.py).
    ('from litert.vendors.', 'from ai_edge_litert.vendors.'),
    # In OSS Bazel, the Apple CoreAI sources get the TFLite schema from
    # //tflite/python:schema_py.
    (
        'from tflite.python import schema_py_generated',
        'from ai_edge_litert import schema_py_generated',
    ),
)


# This extension does the following:
# 1. Add the py.typed marker file to the package.
# 2. Update import statements in .py files to replace 'from litert.python' with
# 'from ai_edge_litert' (see _IMPORT_REPLACEMENTS).
# 3. Set execute permission for executable files.
class CustomBuildPy(_build_py):
  """Command to replace import statements."""

  def run(self):
    super().run()

    if self.dry_run:
      self.announce('Dry run, skipping import replacement.', level=1)  # INFO
      return

    target_dir = self.build_lib

    # Mark the package as typed (PEP 561) so that type checkers use its type
    # hints.
    with open(os.path.join(target_dir, 'ai_edge_litert', 'py.typed'), 'w'):
      pass

    self.announce(
        f'Scanning for .py files in {target_dir} to replace the import'
        ' prefixes in _IMPORT_REPLACEMENTS.',
        level=1,
    )

    modified_count = 0
    for root, _, files in os.walk(target_dir):
      for filename in files:
        if filename.endswith('.py'):
          filepath = os.path.join(root, filename)
          try:
            with open(filepath, 'r', encoding='utf-8') as f:
              content = f.read()

            new_content = content
            for old, new in _IMPORT_REPLACEMENTS:
              new_content = new_content.replace(old, new)
            if content != new_content:
              with open(filepath, 'w', encoding='utf-8') as f:
                f.write(new_content)
              self.announce(f'Replaced imports in: {filepath}', level=1)
              modified_count += 1

          except Exception as e:  # pylint: disable=broad-exception-caught
            self.warn(
                f'Could not process {filepath} for import replacement: {str(e)}'
            )

    if modified_count > 0:
      self.announce(
          f'Finished replacing imports in {modified_count} files.', level=1
      )
    else:
      self.announce(
          'No files were modified: no import prefixes in'
          ' _IMPORT_REPLACEMENTS were found.',
          level=1,
      )

    self.announce(
        f'Scanning for files in {target_dir} to add execute permission.',
        level=1,
    )

    files_updated = 0
    for _, _, build_dir, data_filenames_list in self.data_files:
      for data_filename in data_filenames_list:
        if data_filename in EXECUTABLE_FILENAMES:
          filepath_in_build = os.path.join(build_dir, data_filename)
          if os.path.exists(filepath_in_build):
            self.announce(
                f'Setting execute permission for: {filepath_in_build}', level=1
            )
            try:
              current_mode = os.stat(filepath_in_build).st_mode
              new_mode = (
                  current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
              )

              if current_mode == new_mode:
                self.announce(
                    'Execute permission already effectively set for'
                    f' {filepath_in_build}',
                    level=1,
                )
                files_updated += 1
              else:
                os.chmod(filepath_in_build, new_mode)
                self.announce(
                    'Execute permission successfully set for'
                    f' {filepath_in_build}',
                    level=1,
                )
                files_updated += 1
            except Exception as e:  # pylint: disable=broad-exception-caught
              self.warn(
                  'Failed to set execute permission for'
                  f' {filepath_in_build}: {e}'
              )
          else:
            self.warn(
                f'File {filepath_in_build} (from data_files) not found in build'
                ' directory.'
            )
    if files_updated == 0:
      self.warn('No files were updated.')


setuptools.setup(
    name=PACKAGE_NAME.replace('_', '-'),
    version=PACKAGE_VERSION,
    description=DOCLINES[0],
    long_description='\n'.join(DOCLINES[2:]),
    long_description_content_type='text/plain',
    url='https://developers.google.com/edge/litert',
    author='Google AI Edge Authors',
    license_files=('LICENSE',),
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
    python_requires='>=3.11',
    packages=setuptools.find_packages(exclude=[]),
    package_dir={'': '.'},
    package_data={
        '': [
            '*.so',
            '*.pyd',
            '*.dylib',
            '*.dll',
            '**/*_main',
            '**/*_main.exe',
            '**/*.so',
            '**/*.dylib',
            '**/*.dll',
        ]
    },
    install_requires=[
        'backports.strenum; python_version<"3.11"',
        'flatbuffers',
        'numpy >= 1.23.2',  # Better to keep sync with both TF ci_build
        # and OpenCV-Python requirement.
        'tqdm',
        'typing-extensions',
        'protobuf',
        'ml_dtypes',
    ],
    extras_require={
        'npu-intel': [_sdk_req('intel')],
        'npu-qualcomm': [_sdk_req('qualcomm')],
        'npu-mediatek': [_sdk_req('mediatek')],
        'npu-google-tensor': [_sdk_req('google-tensor')],
        # The hosts and Python versions with `coreai-core` wheels.
        'npu-apple-coreai': [
            _sdk_req(
                'apple-coreai',
                '((sys_platform == "darwin" and platform_machine == "arm64") or'
                ' (sys_platform == "linux" and platform_machine == "x86_64"))'
                ' and python_version >= "3.11"',
            )
        ],
        'npu-sdk': [
            _sdk_req(
                'intel',
                '(sys_platform == "linux" or sys_platform == "win32") and'
                ' (platform_machine == "x86_64" or platform_machine =='
                ' "AMD64")',
            ),
            _sdk_req(
                'qualcomm',
                '(sys_platform == "linux" and (platform_machine == "x86_64"'
                ' or platform_machine == "aarch64" or platform_machine =='
                ' "arm64")) or (sys_platform == "win32" and platform_machine'
                ' == "ARM64")',
            ),
            _sdk_req(
                'mediatek',
                'sys_platform == "linux" and platform_machine == "x86_64"',
            ),
            _sdk_req(
                'google-tensor',
                'sys_platform == "linux" and platform_machine == "x86_64"',
            ),
        ],
        'model-utils': [
            'lark',
            # xdsl 0.37.0 and later reject names that model_utils defines.
            'xdsl>=0.28.0,<0.37.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'litert-benchmark=ai_edge_litert.tools.benchmark_litert_model:main',
        ],
    },
    # Use the custom command for the build_py step
    cmdclass={
        'build_py': CustomBuildPy,
    },
    zip_safe=False,
)
