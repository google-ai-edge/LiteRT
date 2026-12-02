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

"""Python test and binary macros for Apple CoreAI targets that also build on macOS."""

load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_test.bzl", "py_test")
load("//litert/python:pytype.bzl", "pytype_strict_binary", "pytype_strict_contrib_test")

_macos_py_wrapper_test = None
_macos_py_binary_rule = None

def _wrap_py_executable(name, base_rule, wrapper_rule, srcs, main = None, **kwargs):  # buildifier: disable=unused-variable
    base_rule(
        name = name,
        srcs = srcs,
        main = main or srcs[0],
        **kwargs
    )

def coreai_py_test(name, srcs, **kwargs):
    """Drop-in replacement for py_test that also builds and runs on macOS."""
    _wrap_py_executable(
        name = name,
        base_rule = py_test,
        wrapper_rule = _macos_py_wrapper_test,
        srcs = srcs,
        **kwargs
    )

def coreai_pytype_strict_contrib_test(name, srcs, **kwargs):
    """Drop-in replacement for pytype_strict_contrib_test that also builds and runs on macOS."""
    _wrap_py_executable(
        name = name,
        base_rule = pytype_strict_contrib_test,
        wrapper_rule = _macos_py_wrapper_test,
        srcs = srcs,
        **kwargs
    )

def coreai_py_binary(name, srcs, **kwargs):
    """Drop-in replacement for py_binary that also builds and runs on macOS."""
    _wrap_py_executable(
        name = name,
        base_rule = py_binary,
        wrapper_rule = _macos_py_binary_rule,
        srcs = srcs,
        **kwargs
    )

def coreai_pytype_strict_binary(name, srcs, **kwargs):
    """Drop-in replacement for pytype_strict_binary that also builds and runs on macOS."""
    _wrap_py_executable(
        name = name,
        base_rule = pytype_strict_binary,
        wrapper_rule = _macos_py_binary_rule,
        srcs = srcs,
        **kwargs
    )
