// Copyright 2025 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "litert/python/litert_wrapper/tensor_buffer_wrapper/tensor_buffer_wrapper.h"

#include <Python.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/python/litert_wrapper/common/litert_wrapper_utils.h"
#include "tflite/types/half.h"

namespace litert::tensor_buffer_wrapper {

namespace {
bool SetDictItemStringSteal(PyObject* dict, const char* key, PyObject* value) {
  if (value == nullptr) {
    return false;
  }
  const int status = PyDict_SetItemString(dict, key, value);
  Py_DECREF(value);
  return status == 0;
}

size_t ByteWidthOfDTypeImpl(const std::string& dtype) {
  if (dtype == "float32") return 4;
  if (dtype == "float16") return 2;
  if (dtype == "bfloat16") return 2;
  if (dtype == "float8_e4m3fn") return 1;
  if (dtype == "float8_e5m2") return 1;
  if (dtype == "int64") return 8;
  if (dtype == "int32") return 4;
  if (dtype == "int8") return 1;
  if (dtype == "uint8") return 1;
  if (dtype == "bool") return 1;
  return 0;
}
// A deallocator that performs no operation, used when the memory is managed
// externally.
void NoopDeallocator(void*) {}

// Converts a Python list of numeric values to a std::vector<float>.
// Returns true on success, false on failure with error message populated.
bool ConvertPyListToFloatVector(PyObject* py_list, std::vector<float>* out,
                                std::string* error) {
  if (!PyList_Check(py_list)) {
    *error = "Expected a Python list for float32 data";
    return false;
  }
  Py_ssize_t length = PyList_Size(py_list);
  out->reserve(length);
  for (Py_ssize_t i = 0; i < length; ++i) {
    PyObject* item = PyList_GetItem(py_list, i);
    double val = PyFloat_AsDouble(item);
    if ((val == -1.0) && PyErr_Occurred()) {
      *error = "Non-numeric value in float list.";
      return false;
    }
    out->push_back(static_cast<float>(val));
  }
  return true;
}

// Converts a Python list of integers to a std::vector<int64_t>.
// Returns true on success, false on failure with error message populated.
bool ConvertPyListToInt64Vector(PyObject* py_list, std::vector<int64_t>* out,
                                std::string* error) {
  if (!PyList_Check(py_list)) {
    *error = "Expected a Python list for int64 data";
    return false;
  }
  Py_ssize_t length = PyList_Size(py_list);
  out->reserve(length);
  for (Py_ssize_t i = 0; i < length; ++i) {
    PyObject* item = PyList_GetItem(py_list, i);
    if (!PyLong_Check(item)) {
      *error = "Non-integer value in int64 list.";
      return false;
    }
    int64_t val = PyLong_AsLongLong(item);
    if ((val == -1) && PyErr_Occurred()) {
      *error = "Error converting python int to int64.";
      return false;
    }
    out->push_back(val);
  }
  return true;
}

// Converts a Python list of integers to a std::vector<int32_t>.
// Returns true on success, false on failure with error message populated.
bool ConvertPyListToInt32Vector(PyObject* py_list, std::vector<int32_t>* out,
                                std::string* error) {
  if (!PyList_Check(py_list)) {
    *error = "Expected a Python list for int32 data";
    return false;
  }
  Py_ssize_t length = PyList_Size(py_list);
  out->reserve(length);
  for (Py_ssize_t i = 0; i < length; ++i) {
    PyObject* item = PyList_GetItem(py_list, i);
    if (!PyLong_Check(item)) {
      *error = "Non-integer value in int32 list.";
      return false;
    }
    int64_t val = PyLong_AsLong(item);
    if ((val == -1) && PyErr_Occurred()) {
      *error = "Error converting python int to int32.";
      return false;
    }
    out->push_back(static_cast<int32_t>(val));
  }
  return true;
}

// Converts a Python list of numeric values to float16 storage bits.
// Returns true on success, false on failure with error message populated.
bool ConvertPyListToFloat16BitsVector(PyObject* py_list,
                                      std::vector<uint16_t>* out,
                                      std::string* error) {
  if (!PyList_Check(py_list)) {
    *error = "Expected a Python list for float16 data";
    return false;
  }
  Py_ssize_t length = PyList_Size(py_list);
  out->reserve(length);
  for (Py_ssize_t i = 0; i < length; ++i) {
    PyObject* item = PyList_GetItem(py_list, i);
    const double val = PyFloat_AsDouble(item);
    if ((val == -1.0) && PyErr_Occurred()) {
      *error = "Non-numeric value in float16 list.";
      return false;
    }
    out->push_back(tflite::half(static_cast<float>(val)).to_bits());
  }
  return true;
}

// Converts a Python list of integers to a std::vector<int8_t>.
// Returns true on success, false on failure with error message populated.
// Validates that values are within the int8_t range [-128, 127].
bool ConvertPyListToInt8Vector(PyObject* py_list, std::vector<int8_t>* out,
                               std::string* error) {
  if (!PyList_Check(py_list)) {
    *error = "Expected a Python list for int8 data";
    return false;
  }
  Py_ssize_t length = PyList_Size(py_list);
  out->reserve(length);
  for (Py_ssize_t i = 0; i < length; ++i) {
    PyObject* item = PyList_GetItem(py_list, i);
    if (!PyLong_Check(item)) {
      *error = "Non-integer value in int8 list.";
      return false;
    }
    int64_t val = PyLong_AsLong(item);
    if ((val == -1) && PyErr_Occurred()) {
      *error = "Error converting python int to int8.";
      return false;
    }
    if (val < -128 || val > 127) {
      *error = "Value out of range for int8 [-128..127].";
      return false;
    }
    out->push_back(static_cast<int8_t>(val));
  }
  return true;
}

// Converts a Python list of booleans to a std::vector<uint8_t>.
// Returns true on success, false on failure with error message populated.
bool ConvertPyListToBoolVector(PyObject* py_list, std::vector<uint8_t>* out,
                               std::string* error) {
  if (!PyList_Check(py_list)) {
    *error = "Expected a Python list for bool data";
    return false;
  }
  Py_ssize_t length = PyList_Size(py_list);
  out->reserve(length);
  for (Py_ssize_t i = 0; i < length; ++i) {
    PyObject* item = PyList_GetItem(py_list, i);
    int val = PyObject_IsTrue(item);
    if (val < 0) {
      *error = "Error converting python object to bool.";
      return false;
    }
    out->push_back(val != 0 ? 1 : 0);
  }
  return true;
}

// Creates a Python list from a span of float values.
PyObject* BuildPyListFromFloat(absl::Span<const float> data) {
  PyObject* py_list = PyList_New(data.size());
  for (size_t i = 0; i < data.size(); i++) {
    PyList_SetItem(py_list, i, PyFloat_FromDouble(data[i]));
  }
  return py_list;
}

// Creates a Python list from a span of int64_t values.
PyObject* BuildPyListFromInt64(absl::Span<const int64_t> data) {
  PyObject* py_list = PyList_New(data.size());
  for (size_t i = 0; i < data.size(); i++) {
    PyList_SetItem(py_list, i, PyLong_FromLongLong(data[i]));
  }
  return py_list;
}

// Creates a Python list from a span of int32_t values.
PyObject* BuildPyListFromInt32(absl::Span<const int32_t> data) {
  PyObject* py_list = PyList_New(data.size());
  for (size_t i = 0; i < data.size(); i++) {
    PyList_SetItem(py_list, i, PyLong_FromLong(data[i]));
  }
  return py_list;
}

// Creates a Python list of float values from float16 storage bits.
PyObject* BuildPyListFromFloat16(absl::Span<const uint16_t> data) {
  PyObject* py_list = PyList_New(data.size());
  for (size_t i = 0; i < data.size(); i++) {
    PyList_SetItem(py_list, i,
                   PyFloat_FromDouble(
                       static_cast<float>(tflite::half::from_bits(data[i]))));
  }
  return py_list;
}

// Creates a Python list from a span of int8_t values.
PyObject* BuildPyListFromInt8(absl::Span<const int8_t> data) {
  PyObject* py_list = PyList_New(data.size());
  for (size_t i = 0; i < data.size(); i++) {
    PyList_SetItem(py_list, i, PyLong_FromLong(data[i]));
  }
  return py_list;
}

// Creates a Python list of booleans from a span of uint8_t values.
PyObject* BuildPyListFromBool(absl::Span<const uint8_t> data) {
  PyObject* py_list = PyList_New(data.size());
  for (size_t i = 0; i < data.size(); i++) {
    PyList_SetItem(py_list, i, PyBool_FromLong(data[i] != 0 ? 1 : 0));
  }
  return py_list;
}

}  // namespace

// Returns the size in bytes for the given data type.
size_t TensorBufferWrapper::ByteWidthOfDType(const std::string& dtype) {
  return ByteWidthOfDTypeImpl(dtype);
}

namespace {

Expected<TensorBuffer> GetTensorBufferFromCapsule(PyObject* buffer_capsule) {
  if (!PyCapsule_CheckExact(buffer_capsule)) {
    return Unexpected(Status::kErrorInvalidArgument, "invalid capsule");
  }
  void* ptr = PyCapsule_GetPointer(
      buffer_capsule, litert_wrapper_utils::kLiteRtTensorBufferName.data());
  if (!ptr) {
    return Unexpected(Status::kErrorInvalidArgument, "null pointer in capsule");
  }
  return TensorBuffer::WrapCObject(static_cast<LiteRtTensorBuffer>(ptr),
                                   OwnHandle::kNo);
}

PyObject* CopyPythonBufferToTensorBuffer(PyObject* buffer_capsule,
                                         PyObject* py_data,
                                         const std::string& dtype) {
  auto tb_or = GetTensorBufferFromCapsule(buffer_capsule);
  if (!tb_or) {
    return TensorBufferWrapper::ReportError("WriteTensorBuffer: " +
                                            tb_or.Error().Message());
  }
  TensorBuffer tb = std::move(*tb_or);

  const size_t dtype_size = ByteWidthOfDTypeImpl(dtype);
  if (dtype_size == 0) {
    return TensorBufferWrapper::ReportError(
        "WriteTensorBuffer: unsupported dtype '" + dtype + "'");
  }

  Py_buffer py_buf;
  if (PyObject_GetBuffer(py_data, &py_buf, PyBUF_CONTIG_RO) < 0) {
    return nullptr;
  }
  auto release_py_buf = [&py_buf]() { PyBuffer_Release(&py_buf); };
  absl::Cleanup py_buf_cleanup = release_py_buf;

  if (py_buf.len < 0) {
    return TensorBufferWrapper::ReportError(
        "WriteTensorBuffer: invalid negative buffer size");
  }
  if (static_cast<size_t>(py_buf.len) % dtype_size != 0) {
    return TensorBufferWrapper::ReportError(
        "WriteTensorBuffer: buffer size is not aligned with dtype size");
  }

  auto host_mem_addr_or = tb.Lock(TensorBuffer::LockMode::kWrite);
  if (!host_mem_addr_or) {
    return TensorBufferWrapper::ConvertErrorToPyExc(host_mem_addr_or.Error());
  }
  void* host_mem_addr = *host_mem_addr_or;
  absl::Cleanup unlock = [&tb] { (void)tb.Unlock(); };
  auto packed_size_or = tb.PackedSize();
  if (!packed_size_or) {
    return TensorBufferWrapper::ConvertErrorToPyExc(packed_size_or.Error());
  }
  const size_t packed_size = *packed_size_or;
  if (packed_size < static_cast<size_t>(py_buf.len)) {
    return TensorBufferWrapper::ReportError(
        "WriteTensorBuffer: source buffer is larger than the tensor buffer");
  }

  std::memcpy(host_mem_addr, py_buf.buf, py_buf.len);
  Py_RETURN_NONE;
}

PyObject* CopyTensorBufferToPythonBuffer(PyObject* buffer_capsule,
                                         PyObject* py_data,
                                         const std::string& dtype) {
  auto tb_or = GetTensorBufferFromCapsule(buffer_capsule);
  if (!tb_or) {
    return TensorBufferWrapper::ReportError("ReadTensorToBuffer: " +
                                            tb_or.Error().Message());
  }
  TensorBuffer tb = std::move(*tb_or);

  const size_t dtype_size = ByteWidthOfDTypeImpl(dtype);
  if (dtype_size == 0) {
    return TensorBufferWrapper::ReportError(
        "ReadTensorToBuffer: unsupported dtype '" + dtype + "'");
  }

  Py_buffer py_buf;
  if (PyObject_GetBuffer(py_data, &py_buf, PyBUF_CONTIG) < 0) {
    return nullptr;
  }
  auto release_py_buf = [&py_buf]() { PyBuffer_Release(&py_buf); };
  absl::Cleanup py_buf_cleanup = release_py_buf;

  if (py_buf.readonly) {
    return TensorBufferWrapper::ReportError(
        "ReadTensorToBuffer: destination buffer must be writable");
  }
  if (py_buf.len < 0) {
    return TensorBufferWrapper::ReportError(
        "ReadTensorToBuffer: invalid negative buffer size");
  }
  if (static_cast<size_t>(py_buf.len) % dtype_size != 0) {
    return TensorBufferWrapper::ReportError(
        "ReadTensorToBuffer: buffer size is not aligned with dtype size");
  }

  auto host_mem_addr_or = tb.Lock(TensorBuffer::LockMode::kRead);
  if (!host_mem_addr_or) {
    return TensorBufferWrapper::ConvertErrorToPyExc(host_mem_addr_or.Error());
  }
  void* host_mem_addr = *host_mem_addr_or;
  absl::Cleanup unlock = [&tb] { (void)tb.Unlock(); };
  auto packed_size_or = tb.PackedSize();
  if (!packed_size_or) {
    return TensorBufferWrapper::ConvertErrorToPyExc(packed_size_or.Error());
  }
  const size_t packed_size = *packed_size_or;
  if (packed_size < static_cast<size_t>(py_buf.len)) {
    return TensorBufferWrapper::ReportError(
        "ReadTensorToBuffer: destination buffer is larger than the tensor "
        "buffer");
  }

  std::memcpy(py_buf.buf, host_mem_addr, py_buf.len);
  Py_RETURN_NONE;
}

}  // namespace

// Creates a TensorBuffer from existing host memory.
// The memory is referenced, not copied, so the original data must outlive
// the TensorBuffer unless it's explicitly copied.
PyObject* TensorBufferWrapper::CreateFromHostMemory(PyObject* py_data,
                                                    const std::string& dtype,
                                                    Py_ssize_t num_elements) {
  // Acquire a read buffer from py_data
  Py_buffer py_buf;
  if (PyObject_GetBuffer(py_data, &py_buf, PyBUF_CONTIG_RO) < 0) {
    return nullptr;  // PyErr already set
  }

  size_t dtype_size = ByteWidthOfDType(dtype);
  if (dtype_size == 0) {
    PyBuffer_Release(&py_buf);
    return ReportError("Unsupported dtype in CreateFromHostMemory: " + dtype);
  }
  size_t required_size = static_cast<size_t>(num_elements) * dtype_size;
  if (static_cast<size_t>(py_buf.len) < required_size) {
    PyBuffer_Release(&py_buf);
    return ReportError("Python buffer is too small for required size");
  }

  // Create a LiteRtRankedTensorType for 1-D shape
  LiteRtRankedTensorType dummy_type;
  dummy_type.layout.rank = 1;
  dummy_type.layout.dimensions[0] = static_cast<int32_t>(num_elements);
  dummy_type.layout.has_strides = false;

  // Use the shape of the Python buffer when it holds exactly `num_elements`
  // elements, so that the tensor buffer matches a model tensor of that shape.
  if (py_buf.shape != nullptr && py_buf.ndim >= 1 &&
      static_cast<size_t>(py_buf.ndim) <=
          std::size(dummy_type.layout.dimensions)) {
    Py_ssize_t shape_num_elements = 1;
    for (int i = 0; i < py_buf.ndim; ++i) {
      shape_num_elements *= py_buf.shape[i];
    }
    if (shape_num_elements == num_elements) {
      dummy_type.layout.rank = py_buf.ndim;
      for (int i = 0; i < py_buf.ndim; ++i) {
        dummy_type.layout.dimensions[i] = static_cast<int32_t>(py_buf.shape[i]);
      }
    }
  }

  // Set the element type based on the dtype string
  if (dtype == "float32") {
    dummy_type.element_type = kLiteRtElementTypeFloat32;
  } else if (dtype == "float16") {
    dummy_type.element_type = kLiteRtElementTypeFloat16;
  } else if (dtype == "bfloat16") {
    dummy_type.element_type = kLiteRtElementTypeBFloat16;
  } else if (dtype == "float8_e4m3fn") {
    dummy_type.element_type = kLiteRtElementTypeFloat8E4M3FN;
  } else if (dtype == "float8_e5m2") {
    dummy_type.element_type = kLiteRtElementTypeFloat8E5M2;
  } else if (dtype == "int8") {
    dummy_type.element_type = kLiteRtElementTypeInt8;
  } else if (dtype == "uint8") {
    dummy_type.element_type = kLiteRtElementTypeUInt8;
  } else if (dtype == "int64") {
    dummy_type.element_type = kLiteRtElementTypeInt64;
  } else if (dtype == "int32") {
    dummy_type.element_type = kLiteRtElementTypeInt32;
  } else if (dtype == "bool") {
    dummy_type.element_type = kLiteRtElementTypeBool;
  } else {
    dummy_type.element_type = kLiteRtElementTypeNone;
  }

  // Create the tensor buffer
  LiteRtTensorBuffer tensor_buffer = nullptr;
  LiteRtStatus status = LiteRtCreateTensorBufferFromHostMemory(
      &dummy_type, py_buf.buf, required_size, &NoopDeallocator, &tensor_buffer);
  if (status != kLiteRtStatusOk) {
    PyBuffer_Release(&py_buf);
    if (reinterpret_cast<uintptr_t>(py_buf.buf) % 64 != 0) {
      return ReportError(
          "Failed LiteRtCreateTensorBufferFromHostMemory: host memory pointer "
          "is not 64-byte aligned");
    }
    return ReportError("Failed LiteRtCreateTensorBufferFromHostMemory");
  }

  // Create a context structure to manage the lifetime of resources
  struct CapsuleContext {
    Py_buffer py_buf;
    PyObject* py_obj;
    LiteRtTensorBuffer c_tensor_buffer;
  };
  auto* ctx = new CapsuleContext();
  ctx->py_buf = py_buf;
  ctx->py_obj = py_data;
  ctx->c_tensor_buffer = tensor_buffer;

  // Keep a reference to the original py_data to prevent garbage collection
  Py_INCREF(py_data);

  // Define the capsule destructor to clean up resources
  auto capsule_destructor = [](PyObject* capsule) {
    // Safely destroy the tensor buffer if needed
    litert_wrapper_utils::DestroyTensorBufferFromCapsule(capsule);

    // Clean up the capsule context
    auto* context = static_cast<CapsuleContext*>(PyCapsule_GetContext(capsule));
    if (context) {
      PyBuffer_Release(&context->py_buf);
      Py_DECREF(context->py_obj);
      delete context;
    }
  };

  // Create a PyCapsule to own the tensor buffer and associated resources
  PyObject* capsule = PyCapsule_New(
      tensor_buffer, litert_wrapper_utils::kLiteRtTensorBufferName.data(),
      capsule_destructor);
  if (!capsule) {
    LiteRtDestroyTensorBuffer(tensor_buffer);
    PyBuffer_Release(&py_buf);
    Py_DECREF(py_data);
    delete ctx;
    return ReportError("Failed to create capsule in CreateFromHostMemory");
  }
  PyCapsule_SetContext(capsule, ctx);
  return capsule;
}

// Writes data from a Python list to a TensorBuffer.
// Supports float32, int64, int32, and int8 data types.
PyObject* TensorBufferWrapper::WriteTensor(PyObject* buffer_capsule,
                                           PyObject* data_list,
                                           const std::string& dtype) {
  if (!PyList_Check(data_list)) {
    return WriteTensorBuffer(buffer_capsule, data_list, dtype);
  }
  auto tb_or = GetTensorBufferFromCapsule(buffer_capsule);
  if (!tb_or) {
    return ReportError("WriteTensor: " + tb_or.Error().Message());
  }
  TensorBuffer tb = std::move(*tb_or);

  // Convert the Python list to a C++ vector based on the data type
  std::string error;
  if (dtype == "float32") {
    std::vector<float> host_data;
    if (!ConvertPyListToFloatVector(data_list, &host_data, &error)) {
      if (!error.empty()) return ReportError(error);
    }
    if (auto status = tb.Write<float>(absl::MakeConstSpan(host_data)); !status)
      return ConvertErrorToPyExc(status.Error());
    Py_RETURN_NONE;
  }
  if (dtype == "float16") {
    std::vector<uint16_t> host_data;
    if (!ConvertPyListToFloat16BitsVector(data_list, &host_data, &error)) {
      if (!error.empty()) return ReportError(error);
    }
    if (auto status = tb.Write<uint16_t>(absl::MakeConstSpan(host_data));
        !status) {
      return ConvertErrorToPyExc(status.Error());
    }
    Py_RETURN_NONE;
  }
  if (dtype == "int64") {
    std::vector<int64_t> host_data;
    if (!ConvertPyListToInt64Vector(data_list, &host_data, &error)) {
      if (!error.empty()) return ReportError(error);
    }
    if (auto status = tb.Write<int64_t>(absl::MakeConstSpan(host_data));
        !status)
      return ConvertErrorToPyExc(status.Error());
    Py_RETURN_NONE;
  }
  if (dtype == "int32") {
    std::vector<int32_t> host_data;
    if (!ConvertPyListToInt32Vector(data_list, &host_data, &error)) {
      if (!error.empty()) return ReportError(error);
    }
    if (auto status = tb.Write<int32_t>(absl::MakeConstSpan(host_data));
        !status)
      return ConvertErrorToPyExc(status.Error());
    Py_RETURN_NONE;
  }
  if (dtype == "int8") {
    std::vector<int8_t> host_data;
    if (!ConvertPyListToInt8Vector(data_list, &host_data, &error)) {
      if (!error.empty()) return ReportError(error);
    }
    if (auto status = tb.Write<int8_t>(absl::MakeConstSpan(host_data)); !status)
      return ConvertErrorToPyExc(status.Error());
    Py_RETURN_NONE;
  }
  if (dtype == "bool") {
    std::vector<uint8_t> host_data;
    if (!ConvertPyListToBoolVector(data_list, &host_data, &error)) {
      if (!error.empty()) return ReportError(error);
    }
    if (auto status = tb.Write<uint8_t>(absl::MakeConstSpan(host_data));
        !status)
      return ConvertErrorToPyExc(status.Error());
    Py_RETURN_NONE;
  }
  return ReportError("WriteTensor: unsupported dtype '" + dtype + "'");
}

// Reads data from a TensorBuffer into a Python list.
// Supports float32, int64, int32, and int8 data types.
PyObject* TensorBufferWrapper::ReadTensor(PyObject* buffer_capsule,
                                          int num_elements,
                                          const std::string& dtype) {
  auto tb_or = GetTensorBufferFromCapsule(buffer_capsule);
  if (!tb_or) {
    return ReportError("ReadTensor: " + tb_or.Error().Message());
  }
  TensorBuffer tb = std::move(*tb_or);

  if (dtype == "float32") {
    std::vector data(num_elements, 0.f);
    if (auto status = tb.Read<float>(absl::MakeSpan(data)); !status)
      return ConvertErrorToPyExc(status.Error());
    return BuildPyListFromFloat(data);
  }
  if (dtype == "float16") {
    std::vector<uint16_t> data(num_elements, 0);
    if (auto status = tb.Read<uint16_t>(absl::MakeSpan(data)); !status)
      return ConvertErrorToPyExc(status.Error());
    return BuildPyListFromFloat16(data);
  }
  if (dtype == "int64") {
    std::vector<int64_t> data(num_elements, 0);
    if (auto status = tb.Read<int64_t>(absl::MakeSpan(data)); !status)
      return ConvertErrorToPyExc(status.Error());
    return BuildPyListFromInt64(data);
  }
  if (dtype == "int32") {
    std::vector data(num_elements, 0);
    if (auto status = tb.Read<int32_t>(absl::MakeSpan(data)); !status)
      return ConvertErrorToPyExc(status.Error());
    return BuildPyListFromInt32(data);
  }
  if (dtype == "int8") {
    std::vector<int8_t> data(num_elements, 0);
    if (auto status = tb.Read<int8_t>(absl::MakeSpan(data)); !status)
      return ConvertErrorToPyExc(status.Error());
    return BuildPyListFromInt8(data);
  }
  if (dtype == "bool") {
    // Read as uint8_t and return as Python booleans.
    std::vector<uint8_t> data(num_elements, 0);
    if (auto status = tb.Read<uint8_t>(absl::MakeSpan(data)); !status)
      return ConvertErrorToPyExc(status.Error());
    return BuildPyListFromBool(data);
  }
  return ReportError("ReadTensor: unsupported dtype '" + dtype + "'");
}

PyObject* TensorBufferWrapper::WriteTensorBuffer(PyObject* buffer_capsule,
                                                 PyObject* py_data,
                                                 const std::string& dtype) {
  return CopyPythonBufferToTensorBuffer(buffer_capsule, py_data, dtype);
}

PyObject* TensorBufferWrapper::ReadTensorToBuffer(PyObject* buffer_capsule,
                                                  PyObject* py_data,
                                                  const std::string& dtype) {
  return CopyTensorBufferToPythonBuffer(buffer_capsule, py_data, dtype);
}

PyObject* TensorBufferWrapper::GetTensorDetails(PyObject* buffer_capsule) {
  if (!PyCapsule_CheckExact(buffer_capsule)) {
    return ReportError("GetTensorDetails: invalid capsule");
  }
  void* ptr = PyCapsule_GetPointer(
      buffer_capsule, litert_wrapper_utils::kLiteRtTensorBufferName.data());
  if (!ptr) {
    return ReportError("GetTensorDetails: null pointer in capsule");
  }
  TensorBuffer tb = TensorBuffer::WrapCObject(
      static_cast<LiteRtTensorBuffer>(ptr), OwnHandle::kNo);
  auto tensor_type_or = tb.TensorType();
  if (!tensor_type_or) {
    return ConvertErrorToPyExc(tensor_type_or.Error());
  }
  const auto& tensor_type = *tensor_type_or;

  PyObject* tensor_dict = PyDict_New();
  if (tensor_dict == nullptr) {
    return nullptr;
  }
  if (!SetDictItemStringSteal(
          tensor_dict, "dtype",
          PyUnicode_FromString(litert_wrapper_utils::ElementTypeToString(
              tensor_type.ElementType())))) {
    Py_DECREF(tensor_dict);
    return nullptr;
  }
  const auto shape = tensor_type.Layout().Dimensions();
  PyObject* shape_list = PyList_New(shape.size());
  if (shape_list == nullptr) {
    Py_DECREF(tensor_dict);
    return nullptr;
  }
  for (size_t i = 0; i < shape.size(); ++i) {
    PyObject* dim = PyLong_FromLong(shape[i]);
    if (dim == nullptr) {
      Py_DECREF(shape_list);
      Py_DECREF(tensor_dict);
      return nullptr;
    }
    PyList_SetItem(shape_list, i, dim);  // steal ref
  }
  if (!SetDictItemStringSteal(tensor_dict, "shape", shape_list)) {
    Py_DECREF(tensor_dict);
    return nullptr;
  }
  return tensor_dict;
}

// Explicitly destroys a TensorBuffer and releases associated resources.
PyObject* TensorBufferWrapper::DestroyTensorBuffer(PyObject* buffer_capsule) {
  if (PyCapsule_CheckExact(buffer_capsule)) {
    litert_wrapper_utils::DestroyTensorBufferFromCapsule(buffer_capsule);
  }
  Py_RETURN_NONE;
}

// Reports an error by setting a Python exception.
PyObject* TensorBufferWrapper::ReportError(const std::string& msg) {
  PyErr_SetString(PyExc_RuntimeError, msg.c_str());
  return nullptr;
}

// Converts a LiteRT Error to a Python exception.
PyObject* TensorBufferWrapper::ConvertErrorToPyExc(const Error& error) {
  PyErr_Format(PyExc_RuntimeError,
               "TensorBufferWrapper error: code=%d, message=%s",
               static_cast<int>(error.Status()), error.Message().c_str());
  return nullptr;
}

}  // namespace litert::tensor_buffer_wrapper
