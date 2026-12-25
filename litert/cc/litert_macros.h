// Copyright 2024 Google LLC.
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

#ifndef ODML_LITERT_LITERT_CC_LITERT_MACROS_H_
#define ODML_LITERT_LITERT_CC_LITERT_MACROS_H_

#if defined(_WIN32)
#include <malloc.h>
#ifndef alloca
#define alloca _alloca
#endif
#endif  // defined(_WIN32)

#include <cstdlib>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#ifndef LITERT_NO_ABSL
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#else
#include <string_view>
#endif  // LITERT_NO_ABSL
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/cc/internal/litert_source_location.h"
#include "litert/cc/litert_api_types.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_expected.h"

/// @file
/// @brief Defines macros and classes for error handling and status management
/// in LiteRT.

// LITERT_RETURN_IF_ERROR(expr);
// LITERT_RETURN_IF_ERROR(expr, return_value);
//
/// @brief Returns the result of `expr` if it represents a LiteRT error status.
///
/// This macro handles `litert::Expected` objects holding an error, a
/// `LiteRtStatus`, or a `bool` that evaluates to `false`.
///
/// @param return_value An optional custom return value in case of error. When
/// specified, an `ErrorStatusBuilder` variable named `_` holding the result of
/// `expr` can be used to customize the error message.
///
/// By default, the return value is an `ErrorStatusBuilder` constructed from the
/// result of `expr`. The error message of this builder can be customized using
/// its `Log*()` functions and the `<<` operator.
///
/// @code
/// LITERT_RETURN_IF_ERROR(expr) << "Failed while trying to ...";
/// @endcode
///
/// The returned status can be replaced with `SetStatus()`.
///
/// @code
/// LITERT_RETURN_IF_ERROR(expr).SetStatus(litert::Status::kErrorNotFound)
///     << "Failed while trying to ...";
/// @endcode
#define LITERT_RETURN_IF_ERROR(...)                                       \
  LITERT_RETURN_IF_ERROR_SELECT_OVERLOAD(                                 \
      (__VA_ARGS__, LITERT_RETURN_IF_ERROR_2, LITERT_RETURN_IF_ERROR_1))( \
      __VA_ARGS__)

// ASSIGN_OR_RETURN(decl, expr)
// ASSIGN_OR_RETURN(decl, expr, return_value)
//
/// @brief Evaluates an expression that should convert to a `litert::Expected`
/// object.
///
/// - If the object holds a value, it move-assigns the value to `decl`.
/// - If the object holds an error, it returns the error, casting it to a
///   `LiteRtStatus` if required.
///
/// @param return_value An optional custom return value in case of error. When
/// specified, an `ErrorStatusBuilder` variable named `_` holding the result of
/// `expr` can be used to customize the error message.
///
/// @code
/// LITERT_ASSIGN_OR_RETURN(decl, expr, _ << "Failed while trying to ...");
/// @endcode
///
/// The builder can also replace the status that is returned with
/// `SetStatus()`.
///
/// @code
/// LITERT_ASSIGN_OR_RETURN(
///     decl, expr,
///     _.SetStatus(litert::Status::kErrorInvalidArgument)
///         << "Failed while trying to ...");
/// @endcode
///
/// To remap only specific errors, check the error being returned with
/// `StatusValue()` (or `Message()`).
///
/// @code
/// LITERT_ASSIGN_OR_RETURN(
///     decl, expr,
///     _.StatusValue() == litert::Status::kErrorCompilation
///         ? _.SetStatus(litert::Status::kErrorInvalidArgument)
///               << "The model can't be compiled."
///         : _);
/// @endcode
#define LITERT_ASSIGN_OR_RETURN(DECL, ...)                                     \
  LITERT_ASSIGN_OR_RETURN_SELECT_OVERLOAD((DECL, __VA_ARGS__,                  \
                                           LITERT_ASSIGN_OR_RETURN_HELPER_3,   \
                                           LITERT_ASSIGN_OR_RETURN_HELPER_2))( \
      _CONCAT_NAME(expected_value_or_error_, __LINE__), DECL, __VA_ARGS__)

/// @brief Works like `LITERT_RETURN_IF_ERROR` but aborts the process on error.
#define LITERT_ABORT_IF_ERROR(EXPR)                                        \
  if (auto   status = (EXPR); ::litert::ErrorStatusBuilder::IsError(status)) \
  ::litert::LogBeforeAbort(::litert::ErrorStatusBuilder(status))

/// @brief Works like `LITERT_ASSIGN_OR` but aborts the process on error.
#define LITERT_ASSIGN_OR_ABORT(DECL, ...)                                    \
  LITERT_ASSIGN_OR_ABORT_SELECT_OVERLOAD((DECL, __VA_ARGS__,                 \
                                          LITERT_ASSIGN_OR_ABORT_HELPER_3,   \
                                          LITERT_ASSIGN_OR_ABORT_HELPER_2))( \
      _CONCAT_NAME(expected_value_or_error_, __LINE__), DECL, __VA_ARGS__)

namespace litert {

/// @brief A helper class for building and handling error statuses.
///
/// This class can be implicitly converted to either a `LiteRtStatus` or a
/// `litert::Expected` holding an error. This allows it to be used with the
/// `LITERT_RETURN_IF_ERROR` and `LITERT_ASSIGN_OR_RETURN` macros.
///
/// When a C++ error with a message is converted to a `LiteRtStatus`, the
/// message is logged (as an error by default). The log level can be customized
/// with the `Log*()` methods.
///
/// The error message can be extended with additional information using the `<<`
/// operator.
class ErrorStatusBuilder {
 public:
  /// @brief Specializes this class with an implicit conversion to
  /// `litert::Error` and an `IsError()` member.
  template <class Error, class CRTP = void>
  struct ErrorConversion;

  static ErrorStatusBuilder InvalidArgument(
      litert::SourceLocation loc = litert::SourceLocation::current()) {
    return ErrorStatusBuilder(kLiteRtStatusErrorInvalidArgument,
                              std::move(loc));
  }

  static ErrorStatusBuilder WrongVersion(
      litert::SourceLocation loc = litert::SourceLocation::current()) {
    return ErrorStatusBuilder(kLiteRtStatusErrorWrongVersion, std::move(loc));
  }

  template <class T>
  explicit ErrorStatusBuilder(
      T&& error, litert::SourceLocation loc = litert::SourceLocation::current())
      : error_(AsError(std::forward<T>(error))), loc_(loc) {}

  explicit ErrorStatusBuilder(
      litert::Error error,
      litert::SourceLocation loc = litert::SourceLocation::current())
      : error_(error), loc_(loc) {}

  // NOLINTBEGIN(*-explicit-constructor): This class transparently converts to
  // `LiteRtStatus` and `litert::Expected`.

  /// @note This conversion logs the error message if one is present, unless
  /// `NDEBUG` is defined (typically in optimized builds).
  operator LiteRtStatus() const noexcept {
    PrintLog();
    return static_cast<LiteRtStatus>(error_.StatusCC());
  }

  template <class T>
  operator litert::Expected<T>() const noexcept {
    return litert::Unexpected(error_.StatusCC(), LogMessage());
  }

#ifndef LITERT_NO_ABSL
  operator absl::Status() const noexcept { return ToAbslStatus(); }

  template <class T>
  operator absl::StatusOr<T>() const noexcept {
    return ToAbslStatus();
  }
#endif  // LITERT_NO_ABSL
  // NOLINTEND(*-explicit-constructor)

  template <class T>
  static constexpr bool IsError(T&& value) {
    return ErrorConversion<std::decay_t<T>>::IsError(std::forward<T>(value));
  }

  template <class T>
  static litert::Error AsError(T&& value) {
    return ErrorConversion<std::decay_t<T>>::AsError(std::forward<T>(value));
  }

  void PrintLog() const noexcept {
#ifndef NDEBUG
    if (ShouldLog()) {
      auto logger = LiteRtGetDefaultLogger();
      LiteRtLogSeverity __min_severity__;
      if (LiteRtGetMinLoggerSeverity(logger, &__min_severity__) !=
          kLiteRtStatusOk) {
        __min_severity__ = kLiteRtLogSeverityVerbose;
      }
      if (log_level_ >= __min_severity__) {
        LiteRtLoggerLog(logger, log_level_, "%s", LogMessage().c_str());
      }
    }
#endif
  }

  /// @brief Returns the status of the error held by this builder.
  ///
  /// Together with `SetStatus()`, this lets the custom return value of
  /// `LITERT_RETURN_IF_ERROR` and `LITERT_ASSIGN_OR_RETURN` remap specific
  /// errors.
  litert::Status StatusValue() const noexcept { return error_.StatusValue(); }

  /// @brief Returns the message of the error held by this builder.
  ///
  /// The message doesn't include the data appended with the `<<` operator.
  ///
  /// @note The returned reference is invalidated by `SetStatus()`.
  const std::string& Message() const noexcept { return error_.Message(); }

  /// @brief Replaces the status of the error held by this builder.
  ///
  /// The error message and the data appended with the `<<` operator are kept.
  ///
  /// @note `litert::Status::kOk` should not be passed.
  ErrorStatusBuilder& SetStatus(litert::Status status) {
    LITERT_INTERNAL_DCHECK(status != litert::Status::kOk);
    error_ = litert::Error::FromExistingMessage(status, error_.Message());
    return *this;
  }

  /// @brief Appends data to the error message.
  template <class T>
  ErrorStatusBuilder& operator<<(T&& val) {
    if (!extra_log_) {
      extra_log_ = std::make_unique<std::string>();
    }
#ifndef LITERT_NO_ABSL
    absl::StrAppend(extra_log_.get(), std::forward<T>(val));
#else  // LITERT_NO_ABSL
    AppendToLog(*extra_log_, std::forward<T>(val));
#endif  // LITERT_NO_ABSL
    return *this;
  }

  /// @brief Sets the log level used when converting to a `LiteRtStatus`.
  ErrorStatusBuilder& Log(LiteRtLogSeverity log_level) noexcept {
    log_level_ = log_level;
    return *this;
  }

  /// @brief Sets the log level to `verbose` for conversion to a
  /// `LiteRtStatus`.
  ErrorStatusBuilder& LogVerbose() noexcept {
    return Log(kLiteRtLogSeverityVerbose);
  }

  /// @brief Sets the log level to `info` for conversion to a `LiteRtStatus`.
  ErrorStatusBuilder& LogInfo() noexcept { return Log(kLiteRtLogSeverityInfo); }

  /// @brief Sets the log level to `warning` for conversion to a
  /// `LiteRtStatus`.
  ErrorStatusBuilder& LogWarning() noexcept {
    return Log(kLiteRtLogSeverityWarning);
  }

  /// @brief Sets the log level to `error` for conversion to a `LiteRtStatus`.
  ErrorStatusBuilder& LogError() noexcept {
    return Log(kLiteRtLogSeverityError);
  }

  /// @brief Prevents logging any message when converting to a `LiteRtStatus`.
  ErrorStatusBuilder& NoLog() noexcept { return Log(kLiteRtLogSeveritySilent); }

  template <class T>
  static T&& ForwardWrappedValue(Expected<T>& e) {
    return std::move(e.Value());
  }

  template <class T>
  static T& ForwardWrappedValue(Expected<T&>& e) {
    return e.Value();
  }

#ifndef LITERT_NO_ABSL
  template <class T>
  static T&& ForwardWrappedValue(absl::StatusOr<T>& e) {
    return std::move(e).value();
  }

  template <class T>
  static T& ForwardWrappedValue(absl::StatusOr<T&>& e) {
    return e.value();
  }
#endif  // LITERT_NO_ABSL

 private:
  bool ShouldLog() const noexcept {
    return log_level_ != kLiteRtLogSeveritySilent &&
           (!error_.Message().empty() || extra_log_);
  }

#ifndef LITERT_NO_ABSL
  absl::Status ToAbslStatus() const noexcept;
#endif  // LITERT_NO_ABSL
  std::string LogMessage() const;

#ifdef LITERT_NO_ABSL
  static void AppendToLog(std::string& dst, std::string_view val) {
    dst.append(val.data(), val.size());
  }
  static void AppendToLog(std::string& dst, const char* val) {
    if (val != nullptr) {
      dst.append(val);
    }
  }
  static void AppendToLog(std::string& dst, char val) { dst.push_back(val); }
  template <
      class T,
      std::enable_if_t<std::is_arithmetic_v<std::decay_t<T>> &&
                           !std::is_same_v<std::decay_t<T>, char>,
                       int> = 0>
  static void AppendToLog(std::string& dst, T val) {
    dst += std::to_string(val);
  }
#endif  // LITERT_NO_ABSL

  litert::Error error_;
  litert::SourceLocation loc_;
  std::unique_ptr<std::string> extra_log_;
  LiteRtLogSeverity log_level_ = kLiteRtLogSeverityError;
};

// NOLINTBEGIN(*-explicit-constructor)
template <>
struct ErrorStatusBuilder::ErrorConversion<bool> {
  static constexpr bool IsError(bool value) { return !value; };
  static litert::Error AsError(bool value) {
    return litert::Error(Status::kErrorUnknown);
  }
};

template <class T>
struct ErrorStatusBuilder::ErrorConversion<T*>
    : ErrorStatusBuilder::ErrorConversion<bool> {};

template <class T>
struct ErrorStatusBuilder::ErrorConversion<
    T, std::enable_if_t<std::is_arithmetic_v<T>>>
    : ErrorStatusBuilder::ErrorConversion<bool> {};

template <>
struct ErrorStatusBuilder::ErrorConversion<LiteRtStatus> {
  static bool IsError(const LiteRtStatus& value) {
    if (value == kLiteRtStatusOk) {
      internal::expected_detail::ClearLastError();
      return false;
    }
    return true;
  };
  static litert::Error AsError(LiteRtStatus value) {
    return litert::Error(ToStatus(value));
  }
};

template <class T>
struct ErrorStatusBuilder::ErrorConversion<litert::Expected<T>> {
  static constexpr bool IsError(const litert::Expected<T>& value) {
    return !value.HasValue();
  };
  static litert::Error AsError(const litert::Expected<T>& value) {
    return litert::Error(value.Error());
  }
  static litert::Error AsError(litert::Expected<T>&& value) {
    return litert::Error(std::move(value.Error()));
  }
};

template <>
struct ErrorStatusBuilder::ErrorConversion<litert::Unexpected> {
  static constexpr bool IsError(const litert::Unexpected& value) {
    return true;
  };
  static litert::Error AsError(litert::Unexpected&& value) {
    return litert::Error(std::move(value.Error()));
  }
};

#ifndef LITERT_NO_ABSL
template <>
struct ErrorStatusBuilder::ErrorConversion<absl::Status> {
  static bool IsError(const absl::Status& value) { return !value.ok(); };
  static litert::Error AsError(const absl::Status& value);
};

template <class T>
struct ErrorStatusBuilder::ErrorConversion<absl::StatusOr<T>> {
  static bool IsError(const absl::StatusOr<T>& value) { return !value.ok(); };
  static litert::Error AsError(const absl::StatusOr<T>& value) {
    return ErrorStatusBuilder::ErrorConversion<absl::Status>::AsError(
        value.status());
  }
  static litert::Error AsError(absl::StatusOr<T>&& value) {
    return ErrorStatusBuilder::ErrorConversion<absl::Status>::AsError(
        std::move(value.status()));
  }
};
#endif  // LITERT_NO_ABSL

// NOLINTEND(*-explicit-constructor)

class LogBeforeAbort {
 public:
  explicit LogBeforeAbort(ErrorStatusBuilder builder)
      : builder_(std::move(builder)) {}

  ~LogBeforeAbort() {
    // Cast to a LiteRtStatus to trigger the logging mechanism.
    [[maybe_unused]] LiteRtStatus s = static_cast<LiteRtStatus>(builder_);
    std::abort();
  }

  template <class T>
  LogBeforeAbort& operator<<(T&& val) {
    builder_ << val;
    return *this;
  }

 private:
  ErrorStatusBuilder builder_;
};

}  // namespace litert

//////////// Implementation details start here. ///////////////////////

#define LITERT_RETURN_IF_ERROR_SELECT_OVERLOAD_HELPER(_1, _2, OVERLOAD, ...) \
  OVERLOAD

#define LITERT_RETURN_IF_ERROR_SELECT_OVERLOAD(args) \
  LITERT_RETURN_IF_ERROR_SELECT_OVERLOAD_HELPER args

#define LITERT_RETURN_IF_ERROR_1(EXPR) LITERT_RETURN_IF_ERROR_2(EXPR, _)

// NOLINTBEGIN(readability/braces)
#define LITERT_RETURN_IF_ERROR_2(EXPR, RETURN_VALUE)                     \
  if (auto status = EXPR; ::litert::ErrorStatusBuilder::IsError(status)) \
    if (::litert::ErrorStatusBuilder _(std::move(status)); true)         \
  return RETURN_VALUE
// NOLINTEND(readability/braces)

#define LITERT_ASSIGN_OR_RETURN_SELECT_OVERLOAD_HELPER(_1, _2, _3, OVERLOAD, \
                                                       ...)                  \
  OVERLOAD

#define LITERT_ASSIGN_OR_RETURN_SELECT_OVERLOAD(args) \
  LITERT_ASSIGN_OR_RETURN_SELECT_OVERLOAD_HELPER args

#define LITERT_ASSIGN_OR_RETURN_HELPER_2(TMP_VAR, DECL, EXPR) \
  LITERT_ASSIGN_OR_RETURN_HELPER_3(TMP_VAR, DECL, EXPR, _)

#define LITERT_ASSIGN_OR_RETURN_HELPER_3(TMP_VAR, DECL, EXPR, RETURN_VALUE) \
  auto&& TMP_VAR = (EXPR);                                                  \
  if (::litert::ErrorStatusBuilder::IsError(TMP_VAR)) {                     \
    [[maybe_unused]] ::litert::ErrorStatusBuilder _(std::move(TMP_VAR));    \
    return RETURN_VALUE;                                                    \
  }                                                                         \
  _LITERT_STRIP_PARENS(DECL) =                                              \
      ::litert::ErrorStatusBuilder::ForwardWrappedValue(TMP_VAR)

#define LITERT_ASSIGN_OR_ABORT_SELECT_OVERLOAD_HELPER(_1, _2, _3, OVERLOAD, \
                                                      ...)                  \
  OVERLOAD

#define LITERT_ASSIGN_OR_ABORT_SELECT_OVERLOAD(args) \
  LITERT_ASSIGN_OR_ABORT_SELECT_OVERLOAD_HELPER args

#define LITERT_ASSIGN_OR_ABORT_HELPER_2(TMP_VAR, DECL, EXPR) \
  LITERT_ASSIGN_OR_ABORT_HELPER_3(TMP_VAR, DECL, EXPR, _)

#define LITERT_ASSIGN_OR_ABORT_HELPER_3(TMP_VAR, DECL, EXPR, LOG_EXPRESSION) \
  auto&& TMP_VAR = (EXPR);                                                   \
  if (::litert::ErrorStatusBuilder::IsError(TMP_VAR)) {                      \
    ::litert::ErrorStatusBuilder _(std::move(TMP_VAR));                      \
    ::litert::LogBeforeAbort(std::move((LOG_EXPRESSION)));                   \
  }                                                                          \
  _LITERT_STRIP_PARENS(DECL) =                                               \
      ::litert::ErrorStatusBuilder::ForwardWrappedValue(TMP_VAR)

#define _CONCAT_NAME_IMPL(x, y) x##y

#define _CONCAT_NAME(x, y) _CONCAT_NAME_IMPL(x, y)

#define _RETURN_VAL(val) return val

// Removes outer parentheses from X if there are some.
//
// This is useful to allow macros parameters to have commas by putting them
// inside parentheses by stripping those when expanding the macro.
//
// For instance, WITHOUT USING THIS, the following is an error.
// ```
// LITERT_ASSIGN_OR_RETURN(auto [a, b], SomeFunction());
//                                ^   ^
//          The above commas make it such that the macro has 3 arguments
// ```
// Using this, the following works:
// ```
// LITERT_ASSIGN_OR_RETURN((auto [a, b]), SomeFunction());
//                         ^           ^
//          These surround a comma, preventing it to be used as the macro
//          argument separator. They are stripped internally by the macro.
//
// LITERT_ASSIGN_OR_RETURN(auto a, SomeFunction());
//                         ^^^^^^
//         There is no parentheses surrounding the parameter and the macro still
//         works.
// ```
#ifndef _LITERT_STRIP_PARENS
#define _LITERT_STRIP_PARENS(X) _LITERT_ESC(_LITERT_ISH X)
#define _LITERT_ISH(...) _LITERT_ISH __VA_ARGS__
#define _LITERT_ESC(...) _LITERT_ESC_(__VA_ARGS__)
#define _LITERT_ESC_(...) _LITERT_VAN##__VA_ARGS__
#define _LITERT_VAN_LITERT_ISH
#endif

#define LITERT_CHECK_STATUS_HAS_CODE(expr, code) \
  LITERT_INTERNAL_CHECK((expr) == (code));

#define LITERT_CHECK_STATUS_OK(expr) \
  LITERT_CHECK_STATUS_HAS_CODE(expr, kLiteRtStatusOk);

#define LITERT_ENSURE(cond, status, msg) \
  if (!(cond)) {                         \
    LITERT_LOG(LITERT_ERROR, "%s", msg); \
    return status;                       \
  }

#define LITERT_ENSURE_SUPPORTED(cond, msg) \
  LITERT_ENSURE(cond, kLiteRtStatusErrorUnsupported, msg);

#define LITERT_RETURN_IF_ERROR_OR_NOT_MATCHED(expr)                          \
  if (LiteRtStatus status = expr;                                            \
      (status != kLiteRtStatusOk && status != kLiteRtStatusLegalizeNoMatch)) \
    return status;

#define LITERT_STACK_ARRAY(ty, var, size, init) \
  ty* var = (ty*)alloca(sizeof(ty) * size);     \
  for (ty* e = var; e < var + size; ++e) {      \
    *e = init;                                  \
  }

#ifndef LITERT_NO_ABSL
namespace litert::internal::macros_detail {

inline LiteRtStatus ToLiteRtStatus(const absl::StatusCode& code) {
  switch (code) {
    case absl::StatusCode::kOk:
      return kLiteRtStatusOk;
    case absl::StatusCode::kCancelled:
      return kLiteRtStatusErrorTimeoutExpired;
    case absl::StatusCode::kUnknown:
      return kLiteRtStatusErrorUnknown;
    case absl::StatusCode::kInvalidArgument:
      return kLiteRtStatusErrorInvalidArgument;
    case absl::StatusCode::kDeadlineExceeded:
      return kLiteRtStatusErrorTimeoutExpired;
    case absl::StatusCode::kNotFound:
      return kLiteRtStatusErrorNotFound;
    case absl::StatusCode::kAlreadyExists:
      return kLiteRtStatusErrorRuntimeFailure;
    case absl::StatusCode::kPermissionDenied:
      return kLiteRtStatusErrorRuntimeFailure;
    case absl::StatusCode::kResourceExhausted:
      return kLiteRtStatusErrorRuntimeFailure;
    case absl::StatusCode::kFailedPrecondition:
      return kLiteRtStatusErrorRuntimeFailure;
    case absl::StatusCode::kAborted:
      return kLiteRtStatusErrorRuntimeFailure;
    case absl::StatusCode::kOutOfRange:
      return kLiteRtStatusErrorIndexOOB;
    case absl::StatusCode::kUnimplemented:
      return kLiteRtStatusErrorUnsupported;
    case absl::StatusCode::kInternal:
      return kLiteRtStatusErrorUnknown;
    case absl::StatusCode::kUnavailable:
      return kLiteRtStatusErrorNotFound;
    case absl::StatusCode::kDataLoss:
      return kLiteRtStatusErrorRuntimeFailure;
    case absl::StatusCode::kUnauthenticated:
      return kLiteRtStatusErrorRuntimeFailure;
    default:
      return kLiteRtStatusErrorUnknown;
  }
  return kLiteRtStatusErrorUnknown;
}

}  // namespace litert::internal::macros_detail

namespace litert {

inline litert::Error ErrorStatusBuilder::ErrorConversion<absl::Status>::AsError(
    const absl::Status& value) {
  return litert::Error::FromExistingMessage(
      internal::macros_detail::ToLiteRtStatus(value.code()),
      std::string(value.message()));
}

inline absl::Status ErrorStatusBuilder::ToAbslStatus() const noexcept {
  switch (error_.StatusValue()) {
    case Status::kOk:
      return absl::OkStatus();
    case Status::kErrorInvalidArgument:
      return absl::InvalidArgumentError(LogMessage());
    case Status::kErrorMemoryAllocationFailure:
      return absl::ResourceExhaustedError(LogMessage());
    case Status::kErrorRuntimeFailure:
      return absl::InternalError(LogMessage());
    case Status::kErrorMissingInputTensor:
      return absl::InvalidArgumentError(LogMessage());
    case Status::kErrorUnsupported:
      return absl::UnimplementedError(LogMessage());
    case Status::kErrorNotFound:
      return absl::NotFoundError(LogMessage());
    case Status::kErrorTimeoutExpired:
      return absl::DeadlineExceededError(LogMessage());
    case Status::kCancelled:
      return absl::CancelledError(LogMessage());
    case Status::kErrorWrongVersion:
      return absl::FailedPreconditionError(LogMessage());
    case Status::kErrorUnknown:
      return absl::UnknownError(LogMessage());
    case Status::kErrorAlreadyExists:
      return absl::AlreadyExistsError(LogMessage());
    case Status::kErrorFailedPrecondition:
      return absl::FailedPreconditionError(LogMessage());
    case Status::kErrorFileIO:
      return absl::UnavailableError(LogMessage());
    case Status::kErrorInvalidFlatbuffer:
      return absl::InvalidArgumentError(LogMessage());
    case Status::kErrorDynamicLoading:
      return absl::UnavailableError(LogMessage());
    case Status::kErrorSerialization:
      return absl::InternalError(LogMessage());
    case Status::kErrorCompilation:
      return absl::InternalError(LogMessage());
    case Status::kErrorIndexOOB:
      return absl::OutOfRangeError(LogMessage());
    case Status::kErrorInvalidIrType:
      return absl::InvalidArgumentError(LogMessage());
    case Status::kErrorInvalidGraphInvariant:
      return absl::InvalidArgumentError(LogMessage());
    case Status::kErrorGraphModification:
      return absl::InternalError(LogMessage());
    case Status::kErrorInvalidToolConfig:
      return absl::InvalidArgumentError(LogMessage());
    case Status::kLegalizeNoMatch:
      return absl::NotFoundError(LogMessage());
    case Status::kErrorInvalidLegalization:
      return absl::InvalidArgumentError(LogMessage());
    case Status::kPatternNoMatch:
      return absl::NotFoundError(error_.Message());
    case Status::kInvalidTransformation:
      return absl::InvalidArgumentError(error_.Message());
    case Status::kErrorUnsupportedRuntimeVersion:
      return absl::FailedPreconditionError(LogMessage());
    case Status::kErrorUnsupportedCompilerVersion:
      return absl::FailedPreconditionError(LogMessage());
    case Status::kErrorIncompatibleByteCodeVersion:
      return absl::FailedPreconditionError(LogMessage());
    case Status::kErrorShapeInferenceUnsupportedOp:
      return absl::UnimplementedError(LogMessage());
    case Status::kErrorShapeInferenceFailed:
      return absl::InvalidArgumentError(LogMessage());
  }
  return absl::UnknownError(LogMessage());
}

}  // namespace litert
#endif  // LITERT_NO_ABSL

namespace litert {

inline std::string ErrorStatusBuilder::LogMessage() const {
  LiteRtLogger logger = LiteRtGetDefaultLogger();
  LiteRtLogSeverity min_severity;
  if (LiteRtGetMinLoggerSeverity(logger, &min_severity) != kLiteRtStatusOk) {
    min_severity = kLiteRtLogSeverityVerbose;
  }
  if (log_level_ >= min_severity) {
#ifndef LITERT_NO_ABSL
    return absl::StrCat(
        LiteRtGetLogSeverityName(log_level_), ": [", loc_.file_name(), ":",
        loc_.line(), "]", extra_log_ ? " " : "",
        extra_log_ ? absl::string_view(*extra_log_) : absl::string_view(),
        error_.Message().empty() ? "" : "\n└ ", error_.Message());
#else  // LITERT_NO_ABSL
    std::string sstr = LiteRtGetLogSeverityName(log_level_);
    sstr += ": [";
    sstr += loc_.file_name();
    sstr += ':';
    sstr += std::to_string(loc_.line());
    sstr += ']';
    if (extra_log_) {
      sstr += ' ';
      sstr += *extra_log_;
    }
    if (!error_.Message().empty()) {
      sstr += "\n└ ";
      sstr += error_.Message();
    }
    return sstr;
#endif  // LITERT_NO_ABSL
  }
  return "";
}

}  // namespace litert

#endif  // ODML_LITERT_LITERT_CC_LITERT_MACROS_H_
