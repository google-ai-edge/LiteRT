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
"""LiteRT Compiler: lightweight StableHLO-to-TFLite converter.

LiteRT Compiler compiles StableHLO MLIR modules into TFLite (.tflite)
flatbuffers without depending on TensorFlow.
"""

import os

import setuptools
from setuptools.command.build_py import build_py as _build_py  # pylint: disable=g-importing-member

PACKAGE_NAME = os.environ['PROJECT_NAME']
PACKAGE_VERSION = os.environ['PACKAGE_VERSION']
DOCLINES = (__doc__ or '').split('\n')

_EXPORTS_SNIPPET = (
    '\nfrom litert_compiler._litert_compiler import convert\n'
    'from litert_compiler._litert_compiler import flatbuffer_to_mlir\n'
    'from litert_compiler._litert_compiler import mlir_to_flatbuffer\n'
    '\n__all__ = ["convert", "flatbuffer_to_mlir", "mlir_to_flatbuffer"]\n'
)


class CustomBuildPy(_build_py):
  """Re-exports the _litert_compiler entry points from litert_compiler."""

  def run(self):
    super().run()
    if self.dry_run:
      return
    init_path = os.path.join(self.build_lib, 'litert_compiler', '__init__.py')
    if os.path.exists(init_path):
      with open(init_path, 'r', encoding='utf-8') as f:
        content = f.read()
      if '_litert_compiler' not in content:
        with open(init_path, 'a', encoding='utf-8') as f:
          f.write(_EXPORTS_SNIPPET)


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
    keywords='litert tflite compiler stablehlo mlir machine learning',
    classifiers=[
        'Development Status :: 3 - Alpha',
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
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Topic :: Software Development :: Compilers',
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
        ]
    },
    install_requires=[],
    cmdclass={
        'build_py': CustomBuildPy,
    },
    zip_safe=False,
)
