# Copyright 2025 Google LLC.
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

cmake_minimum_required(VERSION 3.20)

# absl strips flag names and registration on Android by default (ABSL_FLAGS_STRIP_NAMES=1),
# which causes absl::ParseCommandLine to see no registered flags at runtime.
# Override this for all flag libraries so flags are always registered.
if(ANDROID)
    add_compile_definitions(ABSL_FLAGS_STRIP_NAMES=0)
endif()

# Common flags
add_library(litert_tool_flags_common STATIC
    common_flags.cc
)

target_include_directories(litert_tool_flags_common
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../..>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../..>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(litert_tool_flags_common
    PUBLIC
        absl::flags
        absl::strings
)

# Flag types
add_library(litert_tool_flags_types STATIC
    flag_types.cc
)

target_include_directories(litert_tool_flags_types
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../..>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../..>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(litert_tool_flags_types
    PUBLIC
        absl::flags
        absl::strings
        absl::string_view
)

# Input shape flags
add_library(litert_tool_flags_input_shape STATIC
    input_shape_flags.cc
)

target_include_directories(litert_tool_flags_input_shape
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../..>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../..>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(litert_tool_flags_input_shape
    PUBLIC
        absl::flags
        absl::strings
)

# Apply plugin flags
add_library(litert_tool_flags_apply_plugin STATIC
    apply_plugin_flags.cc
)

target_include_directories(litert_tool_flags_apply_plugin
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../..>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../..>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(litert_tool_flags_apply_plugin
    PUBLIC
        litert_tool_flags_input_shape
        litert_tool_flags_types
        absl::flags
        absl::strings
)

# Add vendor flags subdirectory
add_subdirectory(vendors)
