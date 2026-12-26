# Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# Qualcomm QNN Tests
cmake_minimum_required(VERSION 3.20)

# Common test library
add_library(litert_test_common STATIC)

target_sources(litert_test_common
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../test/common.cc
)

target_include_directories(litert_test_common PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../../test
    ${CMAKE_CURRENT_SOURCE_DIR}/../../
)

target_link_libraries(litert_test_common PUBLIC
    GTest::gmock
    tensorflow-lite
    absl::string_view
    flatbuffers::flatbuffers
)

add_library(litert_test_load_test_model STATIC)

target_sources(litert_test_load_test_model
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../test/load_test_model.cc
)

target_link_libraries(litert_test_load_test_model PUBLIC
    litert_test_common
    litert_cc_internal
    absl::string_view
)

# Context graph registry test
add_executable(context_graph_registry_test)

target_sources(context_graph_registry_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../dispatch/context_graph_registry_test.cc
)

target_link_libraries(context_graph_registry_test
    PRIVATE
        qnn_context_graph_registry
        litert_runtime_c_api_static
        GTest::gmock
        GTest::gtest_main
)

# Compiler plugin test
add_executable(qnn_compiler_plugin_test)

target_sources(qnn_compiler_plugin_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compiler/qnn_compiler_plugin_test.cc
)

target_link_libraries(qnn_compiler_plugin_test
    PRIVATE
        qnn_compiler_plugin
        litert_test_common
        litert_test_load_test_model
        litert_runtime_c_api_shared_lib 
        GTest::gtest_main
)

# QNN compose graph test
add_executable(qnn_compose_graph_test)

target_sources(qnn_compose_graph_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../compiler/qnn_compose_graph_test.cc
)

target_link_libraries(qnn_compose_graph_test
    PRIVATE
        qnn_compiler_plugin
        qnn_tensor_pool
        qnn_wrappers
        flatbuffers::flatbuffers
        GTest::gtest_main
)

# QNN manager test
add_executable(qnn_manager_test)

target_sources(qnn_manager_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_manager_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../tools/dump.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/utils/test_main.cc
)

target_link_libraries(qnn_manager_test
    PRIVATE
        absl::log_internal_message
        qnn_manager
        litert_test_common
        GTest::gtest
)

# QNN backend model test
add_executable(qnn_model_test)

target_sources(qnn_model_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/qnn_model_test.cc
)

target_link_libraries(qnn_model_test
    PRIVATE
        qnn_model_test_instantiation
        qnn_test_utils
        GTest::gmock
        GTest::gtest_main
)

# QNN HTP platform info test
add_executable(htp_platform_info_test)

target_sources(htp_platform_info_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/htp_platform_info_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/utils/test_utils.cc
)

target_link_libraries(htp_platform_info_test
    PRIVATE
        qnn_manager
        qnn_common
        qnn_soc_table
        GTest::gtest_main
)

# QNN backend builder tests
add_executable(builder_test)

target_sources(builder_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/addn_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/broadcast_to_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/cast_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/conv2d_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/detection_postprocess_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/depthwise_conv2d_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/elementwise_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/embedding_lookup_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/fully_connected_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/fully_connected_int2_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/hadamard_transform_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/local_response_norm_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/onehot_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/pack_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/pad_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/quantize_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/relu_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/spatial_transform_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/spatial_transform_nd_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/splitv_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/squeeze_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/topk_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/transpose_conv_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../qnn_backend_test/builder_test/transpose_conv3d_test.cc
)

target_link_libraries(builder_test
    PRIVATE
        qnn_model_test_instantiation
        qnn_test_utils
        qnn_builders
        flatbuffers::flatbuffers
        GTest::gmock
        GTest::gtest_main
)

# LiteRT dump tool test
add_executable(dump_graph_test)

target_sources(dump_graph_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/dump/dump_graph_test.cc
)

target_link_libraries(dump_graph_test
    PRIVATE
        qnn_dump_graph
        qnn_builders
        qnn_tensor_pool
        qnn_wrappers
        GTest::gtest_main
)

# Core common test
add_executable(common_test)

target_sources(common_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/common_test.cc
)
target_link_libraries(common_test
    PRIVATE
        qnn_common
        GTest::gtest_main
)

# Tensor pool test
add_executable(tensor_pool_test)

target_sources(tensor_pool_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/tensor_pool_test.cc
)

target_link_libraries(tensor_pool_test
    PRIVATE
        qnn_wrappers
        qnn_tensor_pool
        GTest::gtest_main
)

# Op wrapper test
add_executable(op_wrapper_test)

target_sources(op_wrapper_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/wrappers/tests/op_wrapper_test.cc
)

target_link_libraries(op_wrapper_test
    PRIVATE
        qnn_wrappers
        GTest::gtest_main
)

# Tensor wrapper test
add_executable(tensor_wrapper_test)

target_sources(tensor_wrapper_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/wrappers/tests/tensor_wrapper_test.cc
)

target_link_libraries(tensor_wrapper_test
    PRIVATE
        qnn_wrappers
        GTest::gmock
        GTest::gtest_main
)

# Param wrapper test
add_executable(param_wrapper_test)

target_sources(param_wrapper_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/wrappers/tests/param_wrapper_test.cc
)

target_link_libraries(param_wrapper_test
    PRIVATE
        qnn_wrappers
        GTest::gtest_main
)

# Quantize params wrapper test
add_executable(quantize_params_wrapper_test)

target_sources(quantize_params_wrapper_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/wrappers/tests/quantize_params_wrapper_test.cc
)

target_link_libraries(quantize_params_wrapper_test
    PRIVATE
        qnn_wrappers
        GTest::gtest_main
)

# Flexbuffer helpers test
add_executable(flexbuffer_helpers_test)

target_sources(flexbuffer_helpers_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/utils/flexbuffer_helpers_test.cc
)

target_link_libraries(flexbuffer_helpers_test
    PRIVATE
        qnn_flexbuffer_helpers
        flatbuffers::flatbuffers
        GTest::gtest_main
)

# Utils test
add_executable(utils_test)

target_sources(utils_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/utils/utils_test.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/utils/test_main.cc
)

target_link_libraries(utils_test
    PRIVATE
        qnn_common
        qnn_log
        qnn_miscs
        qnn_backends
        GTest::gtest_main
)

# IR backend test
add_executable(ir_backend_test)

target_sources(ir_backend_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/backends/ir_backend_test.cc
)

target_link_libraries(ir_backend_test
    PRIVATE
        qnn_backends
        qnn_common
        qnn_soc_table
        qnn_miscs
        GTest::gtest_main
)

# HTP backend test
add_executable(htp_backend_test)

target_sources(htp_backend_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/backends/htp_backend_test.cc
)

target_link_libraries(htp_backend_test
    PRIVATE
        qnn_backends
        qnn_common
        qnn_soc_table
        qnn_miscs
        GTest::gtest_main
)

# DSP backend test
add_executable(dsp_backend_test)

target_sources(dsp_backend_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/backends/dsp_backend_test.cc
)

target_link_libraries(dsp_backend_test
    PRIVATE
        qnn_backends
        qnn_common
        qnn_soc_table
        qnn_miscs
        GTest::gtest_main
)

# Backend factory test
add_executable(backend_factory_test)

target_sources(backend_factory_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/backends/backend_factory_test.cc
)

target_link_libraries(backend_factory_test
    PRIVATE
        qnn_backends
        qnn_common
        qnn_soc_table
        qnn_miscs
        GTest::gtest_main
)

# Graph config builder test
add_executable(graph_config_builder_test)

target_sources(graph_config_builder_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/backends/graph_config_builder_test.cc
)

target_link_libraries(graph_config_builder_test
    PRIVATE
        qnn_backends
        GTest::gtest_main
)

# LPAI backend test
add_executable(lpai_backend_test)

target_sources(lpai_backend_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/backends/lpai_backend_test.cc
)

target_link_libraries(lpai_backend_test
    PRIVATE
        qnn_backends
        qnn_common
        qnn_soc_table
        qnn_miscs
        GTest::gtest_main
)

# Backend utils test
add_executable(backend_utils_test)

target_sources(backend_utils_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/backends/backend_utils_test.cc
)

target_link_libraries(backend_utils_test
    PRIVATE
        qnn_backends
        qnn_soc_table
        GTest::gtest_main
)

# Transformation test
add_executable(embedding_gemma_test)

target_sources(embedding_gemma_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/transformation/embedding_gemma_test.cc
)

target_link_libraries(embedding_gemma_test
    PRIVATE
        qnn_transformation
        qnn_builders
        qnn_tensor_pool
        qnn_wrappers
        GTest::gtest_main
)

add_executable(graph_to_graph_test)

target_sources(graph_to_graph_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/transformation/graph_to_graph_test.cc
)

target_link_libraries(graph_to_graph_test
    PRIVATE
        qnn_transformation
        qnn_builders
        qnn_tensor_pool
        qnn_wrappers
        GTest::gtest_main
)

add_executable(kv_swapped_attn_test)

target_sources(kv_swapped_attn_test
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../core/transformation/kv_swapped_attn_test.cc
)

target_link_libraries(kv_swapped_attn_test
    PRIVATE
        qnn_transformation
        qnn_builders
        qnn_tensor_pool
        qnn_wrappers
        GTest::gtest_main
)
