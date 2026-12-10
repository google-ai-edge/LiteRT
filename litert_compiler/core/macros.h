/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
// This provides utility macros and functions that are inherently platform
// specific or shared across runtime & converter.
#ifndef THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_CORE_MACROS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_CORE_MACROS_H_

#ifndef TF_LITE_STATIC_MEMORY
namespace mlir::litert_compiler {

// maximum size of a valid flatbuffer
inline constexpr unsigned int flatbuffer_size_max = 2147483648;
// If none zero then the buffer is stored outside of the flatbuffers, string
inline constexpr char tflite_metadata_buffer_location[] = "buffer_location";
// field for minimum runtime version, string
inline constexpr char tflite_metadata_min_runtime_version[] =
    "min_runtime_version";
// the stablehlo op version is supported by the tflite runtime. Newer op
// features (e.g. gather/scatter batching dims) are expanded to this version.
inline constexpr char tflite_supported_stablehlo_version[] = "1.0.0";
// VHLO version the converter legalizes StableHLO to before flatbuffer export.
// 1.2.0 is the first version with si2/ui2 types. Op versions that changed since
// tflite_supported_stablehlo_version are gather_v2, scatter_v2 and
// dynamic_gather_v2 (batching dims). Batching dims are expanded away by the
// compatibility expander; the flatbuffer exporter handles gather_v2/scatter_v2
// (dynamic_gather is not exported in any version). Exporters that serialize
// VHLO (including the LiteRT fork) must handle every op version up to this one.
inline constexpr char tflite_vhlo_serialization_version[] = "1.2.0";

}  // namespace mlir::litert_compiler
#endif

#ifdef _WIN32
#define TFLITE_NOINLINE __declspec(noinline)
#else
#ifdef __has_attribute
#if __has_attribute(noinline)
#define TFLITE_NOINLINE __attribute__((noinline))
#else
#define TFLITE_NOINLINE
#endif  // __has_attribute(noinline)
#else
#define TFLITE_NOINLINE
#endif  // __has_attribute
#endif  // _WIN32

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_COMPILER_CORE_MACROS_H_
