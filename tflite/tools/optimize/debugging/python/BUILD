load("@org_tensorflow//tensorflow:tensorflow.bzl", "py_test")

# QuantizationDebugger for TFLite accuracy tooling.
load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    licenses = ["notice"],
)

py_library(
    name = "debugger",
    srcs = ["debugger.py"],
    # copybara:uncomment type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        "//tflite/python:convert",
        "//tflite/python:interpreter",
        "//tflite/python/metrics",
        "@org_tensorflow//tensorflow/python/util:tf_export",
        "@org_tensorflow//third_party/py/numpy",
    ],
)

py_test(
    name = "debugger_test",
    srcs = [
        "debugger_test.py",
    ],
    exec_properties = {"cpp_link.mem": "16g"},
    strict_deps = True,
    # copybara:uncomment type_checking = False,
    deps = [
        ":debugger",
        "@absl_py//absl/testing:parameterized",
        #internal proto upb dep
        "@org_tensorflow//third_party/py/numpy",
        "@org_tensorflow//tensorflow:tensorflow_py",
        "//tflite/python:convert",
        "//tflite/python:lite",
        "//tflite/python/metrics",
        "@org_tensorflow//tensorflow/python/framework:test_lib",
        "@org_tensorflow//tensorflow/python/platform:client_testlib",
        "@org_tensorflow//tensorflow/python/trackable:autotrackable",
    ],
)
