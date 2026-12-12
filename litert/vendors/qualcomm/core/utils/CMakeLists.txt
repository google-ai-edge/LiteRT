# Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# Qualcomm QNN Core Library
cmake_minimum_required(VERSION 3.20)

# log
add_library(qnn_log STATIC)

# Platform-specific logging
if(CMAKE_SYSTEM_NAME STREQUAL "Android")
    target_sources(qnn_log PRIVATE log_android.cc)
else()
    target_sources(qnn_log PRIVATE log_default.cc)
endif()

target_include_directories(qnn_log
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
        $<$<BOOL:${QAIRT_HEADERS_DIR}>:${QAIRT_HEADERS_DIR}>
)

target_link_libraries(qnn_log
    PUBLIC
        qnn_common
)

if(CMAKE_SYSTEM_NAME STREQUAL "Android")
    target_link_libraries(qnn_log PUBLIC log)
endif()

# miscs
add_library(qnn_miscs STATIC)

target_sources(qnn_miscs PRIVATE miscs.cc)

target_include_directories(qnn_miscs
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<$<BOOL:${QAIRT_HEADERS_DIR}>:${QAIRT_HEADERS_DIR}>
)

target_link_libraries(qnn_miscs
    PUBLIC
        absl::span
    PRIVATE
        absl::crc32c
        absl::string_view
        qnn_log
        qnn_soc_table
)

# qnn_model
add_library(qnn_model STATIC)

target_sources(qnn_model PRIVATE qnn_model.cc)

target_include_directories(qnn_model
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<$<BOOL:${QAIRT_HEADERS_DIR}>:${QAIRT_HEADERS_DIR}>
)

target_link_libraries(qnn_model
    PUBLIC
        absl::flat_hash_set
        absl::span
    PRIVATE
        qnn_log
        qnn_wrappers
)

# flexbuffer_helpers
add_library(qnn_flexbuffer_helpers STATIC)

target_sources(qnn_flexbuffer_helpers PRIVATE flexbuffer_helpers.cc)

target_include_directories(qnn_flexbuffer_helpers
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        ${CMAKE_BINARY_DIR}/flatbuffers/include
)
