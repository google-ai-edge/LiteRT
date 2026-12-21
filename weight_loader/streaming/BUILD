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

# Backend-neutral pieces of weight streaming: the contract of the windowed
# mixture-of-experts ops, the wire format of expert records, and the host
# utilities that every backend shares. Depends on neither the weight loader nor
# the LiteRT runtime, so that a vendor library can link it.

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/odml:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "stream_packing",
    hdrs = ["stream_packing.h"],
)

cc_library(
    name = "stream_metrics",
    hdrs = ["stream_metrics.h"],
)

cc_library(
    name = "expert_record_layout",
    hdrs = ["expert_record_layout.h"],
    deps = ["//litert/c:litert_common"],
)

cc_library(
    name = "packed_expert_codec",
    hdrs = ["packed_expert_codec.h"],
)

cc_library(
    name = "windowed_op_schema",
    hdrs = ["windowed_op_schema.h"],
    deps = [
        ":expert_record_layout",
        "//litert/c:litert_common",
        "@flatbuffers",
    ],
)

cc_library(
    name = "windowed_router",
    hdrs = ["windowed_router.h"],
    deps = [":windowed_op_schema"],
)

cc_library(
    name = "windowed_moe_reference",
    hdrs = ["windowed_moe_reference.h"],
    deps = [
        ":expert_record_layout",
        ":packed_expert_codec",
        ":windowed_op_schema",
    ],
)

cc_library(
    name = "io_executor",
    hdrs = ["io_executor.h"],
)

cc_library(
    name = "expert_record_source",
    hdrs = ["expert_record_source.h"],
    deps = [
        ":expert_record_layout",
        "//litert/c:litert_common",
    ],
)

cc_library(
    name = "lut_moe_record_layout",
    hdrs = ["lut_moe_record_layout.h"],
    deps = [
        ":expert_record_layout",
        ":expert_record_source",
        "//litert/c:litert_common",
    ],
)

cc_library(
    name = "window_slot_table",
    hdrs = ["window_slot_table.h"],
)

# The file behind async_expert_bank_reader: private to this package.
cc_library(
    name = "direct_io_file",
    srcs = ["direct_io_file.cc"],
    hdrs = ["direct_io_file.h"],
    visibility = ["//visibility:private"],
    deps = [
        ":expert_record_source",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//third_party/odml/litert/weight_loader:weight_file_range",
    ],
)

cc_library(
    name = "async_expert_bank_reader",
    srcs = ["async_expert_bank_reader.cc"],
    hdrs = ["async_expert_bank_reader.h"],
    deps = [
        ":direct_io_file",
        ":expert_record_layout",
        ":expert_record_source",
        ":io_executor",
        ":scale_validation",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "direct_io_probe",
    testonly = True,
    srcs = ["testing/direct_io_probe.cc"],
    hdrs = ["testing/direct_io_probe.h"],
    deps = [
        ":direct_io_file",
        ":expert_record_source",
        "//litert/c:litert_common",
        "//third_party/odml/litert/weight_loader:weight_file_range",
    ],
)

cc_library(
    name = "synthetic_expert_bank",
    testonly = True,
    hdrs = ["testing/synthetic_expert_bank.h"],
    deps = [
        ":expert_record_layout",
        ":packed_expert_codec",
    ],
)

cc_library(
    name = "fake_expert_record_source",
    testonly = True,
    hdrs = ["testing/fake_expert_record_source.h"],
    deps = [
        ":expert_record_layout",
        ":expert_record_source",
        ":io_executor",
        ":scale_validation",
        ":synthetic_expert_bank",
        "//litert/c:litert_common",
    ],
)

cc_test(
    name = "stream_packing_test",
    srcs = ["stream_packing_test.cc"],
    deps = [
        ":stream_metrics",
        ":stream_packing",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "expert_record_layout_test",
    srcs = ["expert_record_layout_test.cc"],
    deps = [
        ":expert_record_layout",
        "//litert/c:litert_common",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "lut_moe_record_layout_test",
    srcs = ["lut_moe_record_layout_test.cc"],
    deps = [
        ":expert_record_layout",
        ":expert_record_source",
        ":lut_moe_record_layout",
        "//litert/c:litert_common",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "packed_expert_codec_test",
    srcs = ["packed_expert_codec_test.cc"],
    deps = [
        ":packed_expert_codec",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "windowed_op_schema_test",
    srcs = ["windowed_op_schema_test.cc"],
    deps = [
        ":expert_record_layout",
        ":windowed_op_schema",
        "//litert/c:litert_common",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)

cc_test(
    name = "windowed_router_test",
    srcs = ["windowed_router_test.cc"],
    deps = [
        ":synthetic_expert_bank",
        ":windowed_op_schema",
        ":windowed_router",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "windowed_moe_reference_test",
    srcs = ["windowed_moe_reference_test.cc"],
    deps = [
        ":expert_record_layout",
        ":packed_expert_codec",
        ":synthetic_expert_bank",
        ":windowed_moe_reference",
        ":windowed_op_schema",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "window_slot_table_test",
    srcs = ["window_slot_table_test.cc"],
    deps = [
        ":window_slot_table",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "io_executor_test",
    srcs = ["io_executor_test.cc"],
    deps = [
        ":io_executor",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "fake_expert_record_source_test",
    srcs = ["fake_expert_record_source_test.cc"],
    deps = [
        ":expert_record_layout",
        ":expert_record_source",
        ":fake_expert_record_source",
        ":io_executor",
        ":packed_expert_codec",
        ":synthetic_expert_bank",
        "//litert/c:litert_common",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "direct_io_file_test",
    srcs = ["direct_io_file_test.cc"],
    deps = [
        ":direct_io_file",
        ":expert_record_source",
        ":synthetic_expert_bank",
        "//litert/c:litert_common",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "async_expert_bank_reader_test",
    srcs = ["async_expert_bank_reader_test.cc"],
    deps = [
        ":async_expert_bank_reader",
        ":expert_record_layout",
        ":expert_record_source",
        ":io_executor",
        ":packed_expert_codec",
        ":synthetic_expert_bank",
        "//litert/c:litert_common",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "scale_validation",
    hdrs = ["scale_validation.h"],
)

cc_test(
    name = "scale_validation_test",
    srcs = ["scale_validation_test.cc"],
    deps = [
        ":scale_validation",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "expert_bank_converter",
    srcs = ["expert_bank_converter.cc"],
    hdrs = ["expert_bank_converter.h"],
    deps = [
        ":expert_record_layout",
        ":scale_validation",
        ":stream_packing",
        "//litert/c:litert_common",
        "@com_google_absl//absl/strings",
    ],
)

cc_test(
    name = "expert_bank_converter_test",
    srcs = ["expert_bank_converter_test.cc"],
    deps = [
        ":expert_bank_converter",
        ":expert_record_layout",
        ":packed_expert_codec",
        ":synthetic_expert_bank",
        "//litert/c:litert_common",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_binary(
    name = "convert_expert_bank_v1_to_v2",
    srcs = ["convert_expert_bank_v1_to_v2_main.cc"],
    deps = [":expert_bank_converter"],
)

cc_library(
    name = "io_uring_expert_record_source",
    srcs = ["io_uring_expert_record_source.cc"],
    hdrs = ["io_uring_expert_record_source.h"],
    deps = [
        ":direct_io_file",
        ":expert_record_layout",
        ":expert_record_source",
        ":io_executor",
        ":scale_validation",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "@com_google_absl//absl/strings",
    ],
)

cc_test(
    name = "io_uring_expert_record_source_test",
    srcs = ["io_uring_expert_record_source_test.cc"],
    deps = [
        ":async_expert_bank_reader",
        ":direct_io_file",
        ":expert_record_layout",
        ":expert_record_source",
        ":io_executor",
        ":io_uring_expert_record_source",
        ":packed_expert_codec",
        ":synthetic_expert_bank",
        "//litert/c:litert_common",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "pinned_io_ring",
    srcs = ["pinned_io_ring.cc"],
    hdrs = ["pinned_io_ring.h"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_test(
    name = "pinned_io_ring_test",
    srcs = ["pinned_io_ring_test.cc"],
    deps = [
        ":pinned_io_ring",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "memory_availability",
    srcs = ["memory_availability.cc"],
    hdrs = ["memory_availability.h"],
    deps = [
        ":expert_record_source",
        "@com_google_absl//absl/strings",
    ],
)

cc_test(
    name = "memory_availability_test",
    srcs = ["memory_availability_test.cc"],
    deps = [
        ":expert_record_source",
        ":memory_availability",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "overlapped_expert_record_source",
    srcs = ["overlapped_expert_record_source.cc"],
    hdrs = ["overlapped_expert_record_source.h"],
    deps = [
        ":async_expert_bank_reader",
        ":direct_io_file",
        ":expert_record_layout",
        ":expert_record_source",
        "//litert/c:litert_common",
        "//litert/cc:litert_expected",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_test(
    name = "overlapped_expert_record_source_test",
    srcs = ["overlapped_expert_record_source_test.cc"],
    deps = [
        ":expert_record_source",
        ":overlapped_expert_record_source",
        ":synthetic_expert_bank",
        "//litert/c:litert_common",
        "//third_party/odml/litert/weight_loader:weight_file_range",
        "@com_google_googletest//:gtest_main",
    ],
)

# BEGIN SMOE LANE 2
cc_library(
    name = "lut_op_schema",
    srcs = ["lut_op_schema.cc"],
    hdrs = ["lut_op_schema.h"],
    deps = [
        ":lut_moe_record_layout",
        ":windowed_op_schema",
        "//litert/c:litert_common",
        "@flatbuffers",
    ],
)

cc_test(
    name = "lut_op_schema_test",
    srcs = ["lut_op_schema_test.cc"],
    deps = [
        ":lut_moe_record_layout",
        ":lut_op_schema",
        "//litert/c:litert_common",
        "@com_google_googletest//:gtest_main",
        "@flatbuffers",
    ],
)
# END SMOE LANE 2
