// Copyright 2026 Google LLC.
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

#include "litert/vendors/nvidia/bytecode.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#ifdef _WIN32
#include <filesystem>
#endif
#include <limits>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "absl/numeric/int128.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "farmhash.h"

namespace litert::nvidia {
namespace {

bool IsAbsoluteFilePath(const std::string& path) {
#ifdef _WIN32
  return std::filesystem::path(path).is_absolute();
#else
  return !path.empty() && path.front() == '/';
#endif
}

constexpr uint32_t kMagic = 0x4e52544c;  // "LTRN", little endian.
constexpr uint32_t kAotLocatorMagic =
    0x414e524c;  // "LRNA" (LiteRT NVIDIA AOT), little endian.
constexpr uint32_t kAotManifestMagic =
    0x494e524c;  // "LRNI" (LiteRT NVIDIA index), little endian.

template <typename T>
void AppendScalar(std::vector<uint8_t>& out, T value) {
  const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
  out.insert(out.end(), bytes, bytes + sizeof(T));
}

Expected<void> AppendString(std::vector<uint8_t>& out,
                            const std::string& value) {
  if (value.size() > std::numeric_limits<uint32_t>::max()) {
    return Error(kLiteRtStatusErrorInvalidArgument, "String is too large");
  }
  AppendScalar<uint32_t>(out, static_cast<uint32_t>(value.size()));
  out.insert(out.end(), value.begin(), value.end());
  return {};
}

template <typename T>
Expected<T> ReadScalar(const uint8_t*& cur, const uint8_t* end) {
  if (static_cast<size_t>(end - cur) < sizeof(T)) {
    return Error(kLiteRtStatusErrorInvalidArgument, "Truncated bytecode");
  }
  T value;
  std::memcpy(&value, cur, sizeof(T));
  cur += sizeof(T);
  return value;
}

Expected<std::string> ReadString(const uint8_t*& cur, const uint8_t* end) {
  LITERT_ASSIGN_OR_RETURN(uint32_t size, ReadScalar<uint32_t>(cur, end));
  if (static_cast<size_t>(end - cur) < size) {
    return Error(kLiteRtStatusErrorInvalidArgument, "Truncated string");
  }
  std::string value(reinterpret_cast<const char*>(cur), size);
  cur += size;
  return value;
}

Expected<void> AppendStringVector(std::vector<uint8_t>& out,
                                  const std::vector<std::string>& values) {
  if (values.size() > std::numeric_limits<uint32_t>::max()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Too many TensorRT tensor names");
  }
  AppendScalar<uint32_t>(out, static_cast<uint32_t>(values.size()));
  for (const auto& value : values) {
    LITERT_RETURN_IF_ERROR(AppendString(out, value));
  }
  return {};
}

Expected<std::vector<std::string>> ReadStringVector(const uint8_t*& cur,
                                                    const uint8_t* end) {
  LITERT_ASSIGN_OR_RETURN(uint32_t count, ReadScalar<uint32_t>(cur, end));
  // Every encoded string needs at least its uint32 length field. Bound the
  // allocation before reserve() so malformed bytecode cannot request an
  // attacker-controlled amount of host memory.
  if (count > static_cast<size_t>(end - cur) / sizeof(uint32_t)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT bytecode string count exceeds payload");
  }
  std::vector<std::string> values;
  values.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    LITERT_ASSIGN_OR_RETURN(auto value, ReadString(cur, end));
    values.push_back(std::move(value));
  }
  return values;
}

Expected<void> ValidateTrtLlmHead(
    const TensorRtLlmHead& head, const std::vector<std::string>& output_names) {
  if (head.hidden_output_port >= output_names.size() ||
      head.logits_output_port >= output_names.size() ||
      head.hidden_output_port == head.logits_output_port) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT-LLM head output ports");
  }
  if (output_names[head.hidden_output_port].empty() ||
      !output_names[head.logits_output_port].empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT-LLM head output bindings");
  }
  if (head.k == 0 || head.n == 0 || !std::isfinite(head.soft_cap) ||
      head.soft_cap <= 0.0f) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT-LLM head dimensions or soft cap");
  }
  const uint64_t num_elements =
      static_cast<uint64_t>(head.k) * static_cast<uint64_t>(head.n);
  uint64_t expected_weight_bytes = 0;
  switch (head.weight_format) {
    case TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved:
      if (head.k % 64 != 0 || head.n % 64 != 0) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Invalid TensorRT-LLM W4 head dimensions");
      }
      expected_weight_bytes = (num_elements + 1) / 2;
      break;
    case TensorRtLlmHeadWeightFormat::kInt2TfliteRowMajor:
      if (head.k % 16 != 0) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Invalid TensorRT-LLM W2 head dimensions");
      }
      expected_weight_bytes = (num_elements + 3) / 4;
      break;
    default:
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT-LLM head weight format");
  }
  const uint64_t expected_scale_bytes =
      static_cast<uint64_t>(head.n) * sizeof(uint16_t);
  if (expected_weight_bytes > std::numeric_limits<size_t>::max() ||
      expected_scale_bytes > std::numeric_limits<size_t>::max() ||
      head.packed_weights == nullptr ||
      head.packed_weights_size != static_cast<size_t>(expected_weight_bytes) ||
      head.bf16_scales == nullptr ||
      head.bf16_scales_size != static_cast<size_t>(expected_scale_bytes)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT-LLM head weight or scale payload");
  }
  return {};
}

Expected<size_t> TensorRtWeightBytes(TensorRtWeightDataType data_type,
                                     uint64_t count) {
  if (count == 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT refit weight is empty");
  }
  uint64_t bytes = 0;
  switch (data_type) {
    case TensorRtWeightDataType::kFloat:
    case TensorRtWeightDataType::kInt32:
      if (count > std::numeric_limits<uint64_t>::max() / 4) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT refit weight size overflows");
      }
      bytes = count * 4;
      break;
    case TensorRtWeightDataType::kHalf:
    case TensorRtWeightDataType::kBf16:
      if (count > std::numeric_limits<uint64_t>::max() / 2) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT refit weight size overflows");
      }
      bytes = count * 2;
      break;
    case TensorRtWeightDataType::kInt64:
      if (count > std::numeric_limits<uint64_t>::max() / 8) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT refit weight size overflows");
      }
      bytes = count * 8;
      break;
    case TensorRtWeightDataType::kInt8:
    case TensorRtWeightDataType::kBool:
    case TensorRtWeightDataType::kUint8:
    case TensorRtWeightDataType::kFp8:
    case TensorRtWeightDataType::kE8m0:
      bytes = count;
      break;
    case TensorRtWeightDataType::kInt4:
    case TensorRtWeightDataType::kFp4:
      // Avoid overflowing when rounding an odd uint64_t count upward.
      bytes = count / 2 + count % 2;
      break;
    default:
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Unknown TensorRT refit weight type");
  }
  if (bytes > std::numeric_limits<size_t>::max()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT refit weight is too large");
  }
  return static_cast<size_t>(bytes);
}

void AppendTypedHead(std::vector<uint8_t>& out, const TensorRtLlmHead& head) {
  AppendScalar<uint32_t>(out, head.hidden_output_port);
  AppendScalar<uint32_t>(out, head.logits_output_port);
  AppendScalar<uint32_t>(out, head.k);
  AppendScalar<uint32_t>(out, head.n);
  AppendScalar<float>(out, head.soft_cap);
  AppendScalar<uint32_t>(out, static_cast<uint32_t>(head.weight_format));
  AppendScalar<uint64_t>(out, static_cast<uint64_t>(head.packed_weights_size));
  out.insert(out.end(), head.packed_weights,
             head.packed_weights + head.packed_weights_size);
  AppendScalar<uint64_t>(out, static_cast<uint64_t>(head.bf16_scales_size));
  out.insert(out.end(), head.bf16_scales,
             head.bf16_scales + head.bf16_scales_size);
}

Expected<TensorRtLlmHead> ReadTypedHead(
    const uint8_t*& cur, const uint8_t* end,
    const std::vector<std::string>& output_names) {
  TensorRtLlmHead head;
  LITERT_ASSIGN_OR_RETURN(head.hidden_output_port,
                          ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(head.logits_output_port,
                          ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(head.k, ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(head.n, ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(head.soft_cap, ReadScalar<float>(cur, end));
  LITERT_ASSIGN_OR_RETURN(uint32_t weight_format,
                          ReadScalar<uint32_t>(cur, end));
  head.weight_format = static_cast<TensorRtLlmHeadWeightFormat>(weight_format);
  LITERT_ASSIGN_OR_RETURN(uint64_t weight_size, ReadScalar<uint64_t>(cur, end));
  if (weight_size > static_cast<uint64_t>(end - cur)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Truncated TensorRT-LLM head weights");
  }
  head.packed_weights = cur;
  head.packed_weights_size = static_cast<size_t>(weight_size);
  cur += head.packed_weights_size;
  LITERT_ASSIGN_OR_RETURN(uint64_t scale_size, ReadScalar<uint64_t>(cur, end));
  if (scale_size > static_cast<uint64_t>(end - cur)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Truncated TensorRT-LLM head scales");
  }
  head.bf16_scales = cur;
  head.bf16_scales_size = static_cast<size_t>(scale_size);
  cur += head.bf16_scales_size;
  LITERT_RETURN_IF_ERROR(ValidateTrtLlmHead(head, output_names));
  return head;
}

Expected<void> ValidateStepFeed(const TensorRtStepFeed& feed,
                                const std::vector<std::string>& input_names,
                                const std::vector<std::string>& output_names) {
  const auto port_ok = [&](uint32_t port) {
    return port == kTensorRtStepFeedNoPort || port < input_names.size();
  };
  if (feed.embeddings_port == kTensorRtStepFeedNoPort ||
      !port_ok(feed.embeddings_port) || !port_ok(feed.positions_port) ||
      !port_ok(feed.param_port) || !port_ok(feed.local_mask_port) ||
      !port_ok(feed.global_mask_port) || !port_ok(feed.per_layer_port) ||
      feed.logits_output_port >= output_names.size()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT step feed ports");
  }
  if ((feed.per_layer_port == kTensorRtStepFeedNoPort) !=
      (feed.per_layer_count == 0 && feed.per_layer_width == 0)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT step feed per-layer embeddings");
  }
  const size_t scales_size =
      feed.table_offset == kTensorRtStepFeedNoTable
          ? 0
          : static_cast<size_t>(feed.vocab) * sizeof(float);
  if (feed.vocab == 0 || feed.dim == 0 || feed.dim % 2 != 0 ||
      (feed.table_bits != 4 && feed.table_bits != 2) ||
      (static_cast<uint64_t>(feed.dim) * feed.table_bits) % 8 != 0 ||
      !std::isfinite(feed.table_zero_point) ||
      !std::isfinite(feed.multiplier) || feed.multiplier == 0.0f ||
      feed.row_scales_size != scales_size ||
      (feed.row_scales == nullptr && feed.row_scales_size != 0)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT step feed token table");
  }
  if ((feed.local_mask_port == kTensorRtStepFeedNoPort) != (feed.ring == 0) ||
      feed.window > feed.ring) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT step feed local mask");
  }
  return {};
}

constexpr size_t kStepFeedFixedBytes =
    sizeof(uint32_t) * 14 + sizeof(uint64_t) * 2 + sizeof(float) * 2;

void AppendStepFeed(std::vector<uint8_t>& out, const TensorRtStepFeed& feed) {
  AppendScalar<uint32_t>(out, feed.embeddings_port);
  AppendScalar<uint32_t>(out, feed.positions_port);
  AppendScalar<uint32_t>(out, feed.param_port);
  AppendScalar<uint32_t>(out, feed.local_mask_port);
  AppendScalar<uint32_t>(out, feed.global_mask_port);
  AppendScalar<uint32_t>(out, feed.logits_output_port);
  AppendScalar<uint32_t>(out, feed.vocab);
  AppendScalar<uint32_t>(out, feed.dim);
  AppendScalar<uint32_t>(out, feed.ring);
  AppendScalar<uint32_t>(out, feed.window);
  AppendScalar<uint64_t>(out, feed.table_offset);
  AppendScalar<float>(out, feed.multiplier);
  AppendScalar<uint64_t>(out, static_cast<uint64_t>(feed.row_scales_size));
  out.insert(out.end(), feed.row_scales,
             feed.row_scales + feed.row_scales_size);
  AppendScalar<uint32_t>(out, feed.per_layer_port);
  AppendScalar<uint32_t>(out, feed.per_layer_count);
  AppendScalar<uint32_t>(out, feed.per_layer_width);
  AppendScalar<uint32_t>(out, feed.table_bits);
  AppendScalar<float>(out, feed.table_zero_point);
}

// A version 6 record stops at the row scales, a version 7 record at the
// per-layer embeddings: their table is INT4 with a zero point of 0.
Expected<TensorRtStepFeed> ReadStepFeed(
    const uint8_t*& cur, const uint8_t* end, uint32_t version,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names) {
  TensorRtStepFeed feed;
  LITERT_ASSIGN_OR_RETURN(feed.embeddings_port, ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(feed.positions_port, ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(feed.param_port, ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(feed.local_mask_port, ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(feed.global_mask_port,
                          ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(feed.logits_output_port,
                          ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(feed.vocab, ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(feed.dim, ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(feed.ring, ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(feed.window, ReadScalar<uint32_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(feed.table_offset, ReadScalar<uint64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(feed.multiplier, ReadScalar<float>(cur, end));
  LITERT_ASSIGN_OR_RETURN(uint64_t scales_size, ReadScalar<uint64_t>(cur, end));
  if (scales_size > static_cast<uint64_t>(end - cur)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Truncated TensorRT step feed row scales");
  }
  feed.row_scales = cur;
  feed.row_scales_size = static_cast<size_t>(scales_size);
  cur += feed.row_scales_size;
  if (version >= kTensorRtBytecodeVersionWithPerLayerFeed) {
    LITERT_ASSIGN_OR_RETURN(feed.per_layer_port,
                            ReadScalar<uint32_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(feed.per_layer_count,
                            ReadScalar<uint32_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(feed.per_layer_width,
                            ReadScalar<uint32_t>(cur, end));
  }
  if (version >= kTensorRtBytecodeVersionWithFeedTableFormat) {
    LITERT_ASSIGN_OR_RETURN(feed.table_bits, ReadScalar<uint32_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(feed.table_zero_point, ReadScalar<float>(cur, end));
  }
  LITERT_RETURN_IF_ERROR(ValidateStepFeed(feed, input_names, output_names));
  return feed;
}

Expected<void> ValidateWeightStore(const TensorRtWeightStore& store) {
  const uint64_t granule = store.granule;
  if (!IsAbsoluteFilePath(store.source_path) ||
      absl::StrContains(store.source_path, '\0') || granule == 0 ||
      (granule & (granule - 1)) != 0 || store.weight_data_size == 0 ||
      store.weight_data_size % granule != 0 || store.segments.empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT weight store");
  }
  uint64_t previous_end = 0;
  std::unordered_set<std::string> holder_names;
  for (const auto& segment : store.segments) {
    if (segment.holder_name.empty() ||
        !holder_names.insert(segment.holder_name).second || segment.size == 0 ||
        segment.size % granule != 0 || segment.payload_offset % granule != 0 ||
        segment.payload_offset < previous_end ||
        segment.size > store.weight_data_size ||
        segment.payload_offset > store.weight_data_size - segment.size ||
        segment.pieces.empty()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT weight segment");
    }
    previous_end = segment.payload_offset + segment.size;
    uint64_t piece_end = 0;
    for (const auto& piece : segment.pieces) {
      if (piece.size == 0 || piece.segment_offset < piece_end ||
          piece.size > segment.size ||
          piece.segment_offset > segment.size - piece.size ||
          piece.size > store.source_size ||
          piece.source_offset > store.source_size - piece.size) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Invalid TensorRT weight segment piece");
      }
      piece_end = piece.segment_offset + piece.size;
    }
  }
  uint64_t run_end = 0;
  size_t next_segment = 0;
  for (const auto& run : store.private_runs) {
    if (run.data == nullptr || run.size == 0 || run.offset < run_end ||
        run.size > store.weight_data_size ||
        run.offset > store.weight_data_size - run.size) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT private weight run");
    }
    run_end = run.offset + run.size;
    while (next_segment < store.segments.size() &&
           store.segments[next_segment].payload_offset +
                   store.segments[next_segment].size <=
               run.offset) {
      ++next_segment;
    }
    if (next_segment < store.segments.size() &&
        store.segments[next_segment].payload_offset < run_end) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "TensorRT private weight run overlaps a segment");
    }
  }
  return {};
}

// The serialized size of a weight store, or an error if it overflows.
Expected<size_t> WeightStoreBytes(const TensorRtWeightStore& store) {
  size_t bytes = sizeof(uint32_t) * 3 + store.source_path.size() +
                 sizeof(uint64_t) * 5 + sizeof(int64_t) * 4;
  const auto add = [&](size_t more) {
    if (more > std::numeric_limits<size_t>::max() - bytes) {
      return false;
    }
    bytes += more;
    return true;
  };
  for (const auto& segment : store.segments) {
    if (segment.pieces.size() > std::numeric_limits<uint32_t>::max() ||
        !add(sizeof(uint32_t) * 2 + segment.holder_name.size() +
             sizeof(uint64_t) * 4) ||
        !add(segment.pieces.size() * sizeof(uint64_t) * 3)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "TensorRT weight store size overflows");
    }
  }
  for (const auto& run : store.private_runs) {
    if (!add(sizeof(uint64_t) * 2) || !add(run.size)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "TensorRT weight store size overflows");
    }
  }
  return bytes;
}

Expected<void> AppendWeightStore(std::vector<uint8_t>& out,
                                 const TensorRtWeightStore& store) {
  if (store.segments.size() > std::numeric_limits<uint32_t>::max() ||
      store.private_runs.size() > std::numeric_limits<uint32_t>::max()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Too many TensorRT weight segments or runs");
  }
  LITERT_RETURN_IF_ERROR(AppendString(out, store.source_path));
  AppendScalar<uint64_t>(out, store.source_size);
  AppendScalar<uint64_t>(out, store.source_identity.device);
  AppendScalar<uint64_t>(out, store.source_identity.inode);
  AppendScalar<int64_t>(out, store.source_identity.mtime_seconds);
  AppendScalar<int64_t>(out, store.source_identity.mtime_nanoseconds);
  AppendScalar<int64_t>(out, store.source_identity.ctime_seconds);
  AppendScalar<int64_t>(out, store.source_identity.ctime_nanoseconds);
  AppendScalar<uint64_t>(out, store.granule);
  AppendScalar<uint64_t>(out, store.weight_data_size);
  AppendScalar<uint32_t>(out, static_cast<uint32_t>(store.segments.size()));
  for (const auto& segment : store.segments) {
    LITERT_RETURN_IF_ERROR(AppendString(out, segment.holder_name));
    AppendScalar<uint64_t>(out, segment.size);
    AppendScalar<uint64_t>(out, segment.payload_offset);
    AppendScalar<uint64_t>(out, segment.key.low);
    AppendScalar<uint64_t>(out, segment.key.high);
    AppendScalar<uint32_t>(out, static_cast<uint32_t>(segment.pieces.size()));
    for (const auto& piece : segment.pieces) {
      AppendScalar<uint64_t>(out, piece.source_offset);
      AppendScalar<uint64_t>(out, piece.size);
      AppendScalar<uint64_t>(out, piece.segment_offset);
    }
  }
  AppendScalar<uint32_t>(out, static_cast<uint32_t>(store.private_runs.size()));
  for (const auto& run : store.private_runs) {
    AppendScalar<uint64_t>(out, run.offset);
    AppendScalar<uint64_t>(out, static_cast<uint64_t>(run.size));
    out.insert(out.end(), run.data, run.data + run.size);
  }
  return {};
}

Expected<TensorRtWeightStore> ReadWeightStore(const uint8_t*& cur,
                                              const uint8_t* end) {
  TensorRtWeightStore store;
  LITERT_ASSIGN_OR_RETURN(store.source_path, ReadString(cur, end));
  LITERT_ASSIGN_OR_RETURN(store.source_size, ReadScalar<uint64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(store.source_identity.device,
                          ReadScalar<uint64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(store.source_identity.inode,
                          ReadScalar<uint64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(store.source_identity.mtime_seconds,
                          ReadScalar<int64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(store.source_identity.mtime_nanoseconds,
                          ReadScalar<int64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(store.source_identity.ctime_seconds,
                          ReadScalar<int64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(store.source_identity.ctime_nanoseconds,
                          ReadScalar<int64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(store.granule, ReadScalar<uint64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(store.weight_data_size,
                          ReadScalar<uint64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(uint32_t segment_count,
                          ReadScalar<uint32_t>(cur, end));
  // A segment needs at least its name length, four scalars and a piece count.
  if (segment_count > static_cast<size_t>(end - cur) /
                          (sizeof(uint32_t) * 2 + sizeof(uint64_t) * 4)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT weight segment count exceeds payload");
  }
  store.segments.reserve(segment_count);
  for (uint32_t i = 0; i < segment_count; ++i) {
    TensorRtWeightSegment segment;
    LITERT_ASSIGN_OR_RETURN(segment.holder_name, ReadString(cur, end));
    LITERT_ASSIGN_OR_RETURN(segment.size, ReadScalar<uint64_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(segment.payload_offset,
                            ReadScalar<uint64_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(segment.key.low, ReadScalar<uint64_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(segment.key.high, ReadScalar<uint64_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(uint32_t piece_count,
                            ReadScalar<uint32_t>(cur, end));
    if (piece_count > static_cast<size_t>(end - cur) / (sizeof(uint64_t) * 3)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "TensorRT weight piece count exceeds payload");
    }
    segment.pieces.reserve(piece_count);
    for (uint32_t j = 0; j < piece_count; ++j) {
      TensorRtWeightPiece piece;
      LITERT_ASSIGN_OR_RETURN(piece.source_offset,
                              ReadScalar<uint64_t>(cur, end));
      LITERT_ASSIGN_OR_RETURN(piece.size, ReadScalar<uint64_t>(cur, end));
      LITERT_ASSIGN_OR_RETURN(piece.segment_offset,
                              ReadScalar<uint64_t>(cur, end));
      segment.pieces.push_back(piece);
    }
    store.segments.push_back(std::move(segment));
  }
  LITERT_ASSIGN_OR_RETURN(uint32_t run_count, ReadScalar<uint32_t>(cur, end));
  if (run_count > static_cast<size_t>(end - cur) / (sizeof(uint64_t) * 2)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT private weight run count exceeds payload");
  }
  store.private_runs.reserve(run_count);
  for (uint32_t i = 0; i < run_count; ++i) {
    TensorRtWeightRun run;
    LITERT_ASSIGN_OR_RETURN(run.offset, ReadScalar<uint64_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(uint64_t run_size, ReadScalar<uint64_t>(cur, end));
    if (run_size > static_cast<uint64_t>(end - cur)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Truncated TensorRT private weight run");
    }
    run.data = cur;
    run.size = static_cast<size_t>(run_size);
    cur += run.size;
    store.private_runs.push_back(run);
  }
  LITERT_RETURN_IF_ERROR(ValidateWeightStore(store));
  return store;
}

Expected<TensorRtBytecode> ParseSharedWeightBundle(const uint8_t*& cur,
                                                   const uint8_t* end,
                                                   const char* function_name,
                                                   uint32_t version) {
  struct SharedWeightView {
    TensorRtWeightDataType data_type;
    uint64_t count;
    const uint8_t* data;
    size_t size;
  };

  LITERT_ASSIGN_OR_RETURN(uint32_t shared_count,
                          ReadScalar<uint32_t>(cur, end));
  if (shared_count > static_cast<size_t>(end - cur) /
                         (sizeof(int32_t) + sizeof(uint64_t) * 2)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT shared weight count exceeds payload");
  }
  std::vector<SharedWeightView> shared_weights;
  shared_weights.reserve(shared_count);
  for (uint32_t i = 0; i < shared_count; ++i) {
    LITERT_ASSIGN_OR_RETURN(int32_t data_type_value,
                            ReadScalar<int32_t>(cur, end));
    const auto data_type = static_cast<TensorRtWeightDataType>(data_type_value);
    LITERT_ASSIGN_OR_RETURN(uint64_t count, ReadScalar<uint64_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(uint64_t size_u64, ReadScalar<uint64_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(size_t expected_size,
                            TensorRtWeightBytes(data_type, count));
    if (size_u64 != expected_size ||
        size_u64 > static_cast<uint64_t>(end - cur)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT shared weight payload size");
    }
    shared_weights.push_back(
        {data_type, count, cur, static_cast<size_t>(size_u64)});
    cur += static_cast<size_t>(size_u64);
  }

  LITERT_ASSIGN_OR_RETURN(uint32_t entry_count, ReadScalar<uint32_t>(cur, end));
  if (entry_count == 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT shared weight bundle has no engines");
  }
  const bool select_only_entry = function_name == nullptr && entry_count == 1;
  if (function_name == nullptr && !select_only_entry) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT bundle engine name is required");
  }

  TensorRtBytecode selected;
  bool found = false;
  std::unordered_set<std::string> function_names;
  for (uint32_t i = 0; i < entry_count; ++i) {
    LITERT_ASSIGN_OR_RETURN(auto entry_function_name, ReadString(cur, end));
    if (!function_names.insert(entry_function_name).second) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Duplicate TensorRT bundle engine name");
    }
    LITERT_ASSIGN_OR_RETURN(auto input_names, ReadStringVector(cur, end));
    LITERT_ASSIGN_OR_RETURN(auto output_names, ReadStringVector(cur, end));
    LITERT_ASSIGN_OR_RETURN(uint64_t engine_size_u64,
                            ReadScalar<uint64_t>(cur, end));
    if (engine_size_u64 == 0 ||
        engine_size_u64 > static_cast<uint64_t>(end - cur)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT bundle engine payload");
    }
    const uint8_t* engine_data = cur;
    const size_t engine_size = static_cast<size_t>(engine_size_u64);
    cur += engine_size;

    LITERT_ASSIGN_OR_RETURN(uint32_t has_head, ReadScalar<uint32_t>(cur, end));
    if (has_head > 1) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT bundle head marker");
    }
    std::optional<TensorRtLlmHead> head;
    if (has_head != 0) {
      LITERT_ASSIGN_OR_RETURN(head, ReadTypedHead(cur, end, output_names));
    }

    LITERT_ASSIGN_OR_RETURN(uint32_t refit_count,
                            ReadScalar<uint32_t>(cur, end));
    if (refit_count > static_cast<size_t>(end - cur) / (sizeof(uint32_t) * 2)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "TensorRT refit weight count exceeds payload");
    }
    const bool is_selected =
        select_only_entry || entry_function_name == function_name;
    std::vector<TensorRtRefitWeight> refit_weights;
    if (is_selected) {
      refit_weights.reserve(refit_count);
    }
    std::unordered_set<std::string> refit_names;
    for (uint32_t j = 0; j < refit_count; ++j) {
      LITERT_ASSIGN_OR_RETURN(auto refit_name, ReadString(cur, end));
      LITERT_ASSIGN_OR_RETURN(uint32_t shared_index,
                              ReadScalar<uint32_t>(cur, end));
      if (shared_index >= shared_weights.size()) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT refit weight index is out of range");
      }
      if (is_selected) {
        if (!refit_names.insert(refit_name).second) {
          return Error(kLiteRtStatusErrorInvalidArgument,
                       "Duplicate TensorRT refit weight name");
        }
        const auto& shared = shared_weights[shared_index];
        refit_weights.push_back({std::move(refit_name), shared.data_type,
                                 shared.count, shared.data, shared.size});
      }
    }

    std::optional<TensorRtWeightStore> weight_store;
    if (version >= kTensorRtBytecodeVersionWithWeightStore) {
      LITERT_ASSIGN_OR_RETURN(uint32_t has_store,
                              ReadScalar<uint32_t>(cur, end));
      if (has_store > 1) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Invalid TensorRT bundle weight store marker");
      }
      if (has_store != 0) {
        LITERT_ASSIGN_OR_RETURN(weight_store, ReadWeightStore(cur, end));
      }
    }
    std::optional<TensorRtStepFeed> step_feed;
    if (version >= kTensorRtBytecodeVersionWithStepFeed) {
      LITERT_ASSIGN_OR_RETURN(uint32_t has_feed,
                              ReadScalar<uint32_t>(cur, end));
      if (has_feed > 1) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Invalid TensorRT bundle step feed marker");
      }
      if (has_feed != 0) {
        LITERT_ASSIGN_OR_RETURN(
            step_feed,
            ReadStepFeed(cur, end, version, input_names, output_names));
      }
    }

    if (is_selected) {
      if (found) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT bundle engine selection is ambiguous");
      }
      found = true;
      selected.version = version;
      selected.weight_store = std::move(weight_store);
      selected.function_name = std::move(entry_function_name);
      selected.input_names = std::move(input_names);
      selected.output_names = std::move(output_names);
      selected.engine_data = engine_data;
      selected.engine_size = engine_size;
      selected.trtllm_head = std::move(head);
      selected.refit_weights = std::move(refit_weights);
      selected.step_feed = std::move(step_feed);
    }
  }
  if (cur != end) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Unexpected trailing TensorRT bundle data");
  }
  if (!found) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT bundle engine was not found");
  }
  return selected;
}

}  // namespace

Expected<std::vector<uint8_t>> PackTensorRtBytecode(
    const std::string& function_name, const std::vector<std::string>& inputs,
    const std::vector<std::string>& outputs, const void* engine_data,
    size_t engine_size, const TensorRtLlmHead* trtllm_head, uint32_t flags) {
  if (engine_data == nullptr || engine_size == 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT engine bytecode is empty");
  }
  if (engine_size > std::numeric_limits<uint64_t>::max()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT engine too large");
  }
  if ((flags & ~kTensorRtBytecodeKnownFlags) != 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Unknown TensorRT bytecode flags");
  }
  if (flags != 0 && trtllm_head != nullptr) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT bytecode flags cannot be combined with an external "
                 "LLM head");
  }
  if (trtllm_head != nullptr) {
    LITERT_RETURN_IF_ERROR(ValidateTrtLlmHead(*trtllm_head, outputs));
  }

  uint32_t version = kTensorRtBytecodeVersion;
  if (trtllm_head != nullptr) {
    version = trtllm_head->weight_format ==
                      TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved
                  ? kTensorRtBytecodeVersionWithTrtLlmHead
                  : kTensorRtBytecodeVersionWithTypedHead;
  } else if (flags != 0) {
    version = kTensorRtBytecodeVersionWithFlags;
  }

  std::vector<uint8_t> out;
  out.reserve(
      sizeof(uint32_t) * 5 + function_name.size() + inputs.size() * 32 +
      outputs.size() * 32 + engine_size +
      (flags != 0 ? sizeof(uint32_t) : 0) +
      (trtllm_head == nullptr
           ? 0
           : sizeof(uint32_t) *
                     (version == kTensorRtBytecodeVersionWithTypedHead ? 6
                                                                       : 5) +
                 sizeof(uint64_t) * 2 + trtllm_head->packed_weights_size +
                 trtllm_head->bf16_scales_size));
  AppendScalar<uint32_t>(out, kMagic);
  AppendScalar<uint32_t>(out, version);
  LITERT_RETURN_IF_ERROR(AppendString(out, function_name));
  LITERT_RETURN_IF_ERROR(AppendStringVector(out, inputs));
  LITERT_RETURN_IF_ERROR(AppendStringVector(out, outputs));
  AppendScalar<uint64_t>(out, static_cast<uint64_t>(engine_size));
  const auto* engine_bytes = static_cast<const uint8_t*>(engine_data);
  out.insert(out.end(), engine_bytes, engine_bytes + engine_size);
  if (version == kTensorRtBytecodeVersionWithFlags) {
    AppendScalar<uint32_t>(out, flags);
  }
  if (trtllm_head != nullptr) {
    AppendScalar<uint32_t>(out, trtllm_head->hidden_output_port);
    AppendScalar<uint32_t>(out, trtllm_head->logits_output_port);
    AppendScalar<uint32_t>(out, trtllm_head->k);
    AppendScalar<uint32_t>(out, trtllm_head->n);
    AppendScalar<float>(out, trtllm_head->soft_cap);
    if (version == kTensorRtBytecodeVersionWithTypedHead) {
      AppendScalar<uint32_t>(out,
                             static_cast<uint32_t>(trtllm_head->weight_format));
    }
    AppendScalar<uint64_t>(
        out, static_cast<uint64_t>(trtllm_head->packed_weights_size));
    out.insert(out.end(), trtllm_head->packed_weights,
               trtllm_head->packed_weights + trtllm_head->packed_weights_size);
    AppendScalar<uint64_t>(
        out, static_cast<uint64_t>(trtllm_head->bf16_scales_size));
    out.insert(out.end(), trtllm_head->bf16_scales,
               trtllm_head->bf16_scales + trtllm_head->bf16_scales_size);
  }
  return out;
}

namespace {

struct TensorRtSharedWeightPackView {
  TensorRtWeightDataType data_type;
  uint64_t count;
  const std::vector<uint8_t>* data;
};

Expected<std::vector<uint8_t>> PackTensorRtSharedWeightBundleImpl(
    const std::vector<TensorRtSharedWeightPackView>& shared_weights,
    const std::vector<TensorRtBundleEntry>& entries) {
  if (shared_weights.size() > std::numeric_limits<uint32_t>::max() ||
      entries.empty() ||
      entries.size() > std::numeric_limits<uint32_t>::max()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT shared weight bundle size");
  }

  size_t reserve_size = sizeof(uint32_t) * 4;
  auto add_reserve_size = [&](size_t bytes) -> bool {
    if (bytes > std::numeric_limits<size_t>::max() - reserve_size) {
      return false;
    }
    reserve_size += bytes;
    return true;
  };
  for (const auto& weight : shared_weights) {
    LITERT_ASSIGN_OR_RETURN(
        size_t expected_size,
        TensorRtWeightBytes(weight.data_type, weight.count));
    if (weight.data == nullptr || weight.data->size() != expected_size ||
        !add_reserve_size(sizeof(int32_t) + sizeof(uint64_t) * 2) ||
        !add_reserve_size(weight.data->size())) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT shared weight");
    }
  }

  // An entry with a weight store makes the bundle a version 5 one, in which
  // every entry says whether it has a store; an entry with a step feed a
  // version 6 one, in which every entry says both.
  bool with_weight_store = false;
  bool with_step_feed = false;
  std::unordered_set<std::string> function_names;
  for (const auto& entry : entries) {
    if (entry.function_name.empty() ||
        !function_names.insert(entry.function_name).second ||
        entry.engine_data == nullptr || entry.engine_size == 0 ||
        entry.engine_size > std::numeric_limits<uint64_t>::max() ||
        entry.refit_weights.size() > std::numeric_limits<uint32_t>::max()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT bundle engine entry");
    }
    if (entry.trtllm_head != nullptr) {
      LITERT_RETURN_IF_ERROR(
          ValidateTrtLlmHead(*entry.trtllm_head, entry.output_names));
    }
    std::unordered_set<std::string> refit_names;
    for (const auto& ref : entry.refit_weights) {
      if (ref.name.empty() || !refit_names.insert(ref.name).second ||
          ref.shared_weight_index >= shared_weights.size()) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Invalid TensorRT bundle refit reference");
      }
      if (!add_reserve_size(sizeof(uint32_t) * 2 + ref.name.size())) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT bundle size overflows");
      }
    }
    if (!add_reserve_size(sizeof(uint32_t) * 5 + sizeof(uint64_t)) ||
        !add_reserve_size(entry.function_name.size()) ||
        !add_reserve_size(entry.engine_size)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "TensorRT bundle size overflows");
    }
    for (const auto& name : entry.input_names) {
      if (!add_reserve_size(sizeof(uint32_t) + name.size())) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT bundle size overflows");
      }
    }
    for (const auto& name : entry.output_names) {
      if (!add_reserve_size(sizeof(uint32_t) + name.size())) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT bundle size overflows");
      }
    }
    if (entry.trtllm_head != nullptr) {
      const auto& head = *entry.trtllm_head;
      if (!add_reserve_size(sizeof(uint32_t) * 6 + sizeof(uint64_t) * 2) ||
          !add_reserve_size(head.packed_weights_size) ||
          !add_reserve_size(head.bf16_scales_size)) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT bundle size overflows");
      }
    }
    if (entry.weight_store != nullptr) {
      LITERT_RETURN_IF_ERROR(ValidateWeightStore(*entry.weight_store));
      LITERT_ASSIGN_OR_RETURN(const size_t store_bytes,
                              WeightStoreBytes(*entry.weight_store));
      if (!add_reserve_size(store_bytes)) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT bundle size overflows");
      }
      with_weight_store = true;
    }
    if (entry.step_feed != nullptr) {
      LITERT_RETURN_IF_ERROR(ValidateStepFeed(
          *entry.step_feed, entry.input_names, entry.output_names));
      if (!add_reserve_size(kStepFeedFixedBytes) ||
          !add_reserve_size(entry.step_feed->row_scales_size)) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "TensorRT bundle size overflows");
      }
      with_step_feed = true;
    }
    if (!add_reserve_size(sizeof(uint32_t) * 2)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "TensorRT bundle size overflows");
    }
  }
  if (with_step_feed) {
    with_weight_store = true;
  }

  std::vector<uint8_t> out;
  out.reserve(reserve_size);
  AppendScalar<uint32_t>(out, kMagic);
  AppendScalar<uint32_t>(
      out, with_step_feed      ? kTensorRtBytecodeVersionWithFeedTableFormat
           : with_weight_store ? kTensorRtBytecodeVersionWithWeightStore
                               : kTensorRtBytecodeVersionWithSharedWeights);
  AppendScalar<uint32_t>(out, static_cast<uint32_t>(shared_weights.size()));
  for (const auto& weight : shared_weights) {
    AppendScalar<int32_t>(out, static_cast<int32_t>(weight.data_type));
    AppendScalar<uint64_t>(out, weight.count);
    AppendScalar<uint64_t>(out, static_cast<uint64_t>(weight.data->size()));
    out.insert(out.end(), weight.data->begin(), weight.data->end());
  }
  AppendScalar<uint32_t>(out, static_cast<uint32_t>(entries.size()));
  for (const auto& entry : entries) {
    LITERT_RETURN_IF_ERROR(AppendString(out, entry.function_name));
    LITERT_RETURN_IF_ERROR(AppendStringVector(out, entry.input_names));
    LITERT_RETURN_IF_ERROR(AppendStringVector(out, entry.output_names));
    AppendScalar<uint64_t>(out, static_cast<uint64_t>(entry.engine_size));
    const auto* engine_bytes = static_cast<const uint8_t*>(entry.engine_data);
    out.insert(out.end(), engine_bytes, engine_bytes + entry.engine_size);
    AppendScalar<uint32_t>(out, entry.trtllm_head != nullptr ? 1 : 0);
    if (entry.trtllm_head != nullptr) {
      AppendTypedHead(out, *entry.trtllm_head);
    }
    AppendScalar<uint32_t>(out,
                           static_cast<uint32_t>(entry.refit_weights.size()));
    for (const auto& ref : entry.refit_weights) {
      LITERT_RETURN_IF_ERROR(AppendString(out, ref.name));
      AppendScalar<uint32_t>(out, ref.shared_weight_index);
    }
    if (with_weight_store) {
      AppendScalar<uint32_t>(out, entry.weight_store != nullptr ? 1 : 0);
      if (entry.weight_store != nullptr) {
        LITERT_RETURN_IF_ERROR(AppendWeightStore(out, *entry.weight_store));
      }
    }
    if (with_step_feed) {
      AppendScalar<uint32_t>(out, entry.step_feed != nullptr ? 1 : 0);
      if (entry.step_feed != nullptr) {
        AppendStepFeed(out, *entry.step_feed);
      }
    }
  }
  return out;
}

}  // namespace

Expected<std::vector<uint8_t>> PackTensorRtSharedWeightBundle(
    const std::vector<TensorRtSharedWeight>& shared_weights,
    const std::vector<TensorRtBundleEntry>& entries) {
  std::vector<TensorRtSharedWeightPackView> views;
  views.reserve(shared_weights.size());
  for (const auto& weight : shared_weights) {
    views.push_back({weight.data_type, weight.count, &weight.data});
  }
  return PackTensorRtSharedWeightBundleImpl(views, entries);
}

Expected<std::vector<uint8_t>> PackTensorRtSharedWeightShard(
    const std::vector<TensorRtSharedWeight>& shared_weights,
    const TensorRtBundleEntry& entry) {
  std::vector<TensorRtSharedWeightPackView> shard_weights;
  shard_weights.reserve(entry.refit_weights.size());
  std::vector<uint32_t> global_to_local(shared_weights.size(),
                                        std::numeric_limits<uint32_t>::max());
  TensorRtBundleEntry shard_entry = entry;
  shard_entry.refit_weights.clear();
  shard_entry.refit_weights.reserve(entry.refit_weights.size());
  for (const auto& ref : entry.refit_weights) {
    if (ref.shared_weight_index >= shared_weights.size()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT bundle refit reference");
    }
    uint32_t& local_index = global_to_local[ref.shared_weight_index];
    if (local_index == std::numeric_limits<uint32_t>::max()) {
      if (shard_weights.size() >= std::numeric_limits<uint32_t>::max()) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Too many TensorRT shard weights");
      }
      local_index = static_cast<uint32_t>(shard_weights.size());
      const auto& weight = shared_weights[ref.shared_weight_index];
      shard_weights.push_back({weight.data_type, weight.count, &weight.data});
    }
    shard_entry.refit_weights.push_back({ref.name, local_index});
  }
  return PackTensorRtSharedWeightBundleImpl(shard_weights, {shard_entry});
}

namespace {

inline uint64_t ShiftMix(uint64_t val) { return val ^ (val >> 47); }

inline uint64_t FingerprintCat64(uint64_t fp1, uint64_t fp2) {
  static const uint64_t kMul = 0xc6a4a7935bd1e995ULL;
  uint64_t result = fp1 ^ kMul;
  result ^= ShiftMix(fp2 * kMul) * kMul;
  result *= kMul;
  result = ShiftMix(result) * kMul;
  result = ShiftMix(result);
  return result;
}

inline TensorRtArtifactFingerprint FingerprintCat128(
    const TensorRtArtifactFingerprint& a,
    const TensorRtArtifactFingerprint& b) {
  return {FingerprintCat64(a.low, b.low), FingerprintCat64(a.high, b.high)};
}

inline TensorRtArtifactFingerprint FingerprintCat128(
    const TensorRtArtifactFingerprint& a, uint64_t b) {
  auto x = FingerprintCat64(a.low, b);
  return {x, FingerprintCat64(a.high, x)};
}

inline TensorRtArtifactFingerprint Fingerprint128(const void* data,
                                                 size_t size) {
  const auto fp =
      util::Fingerprint128(static_cast<const char*>(data), size);
  return {util::Uint128Low64(fp), util::Uint128High64(fp)};
}

}  // namespace

TensorRtArtifactFingerprint FingerprintTensorRtArtifact(const void* data,
                                                        size_t size) {
  if (data == nullptr || size == 0) {
    return {};
  }
  return Fingerprint128(data, size);
}

void TensorRtAotFingerprintBuilder::Add(const void* data, size_t size) {
  if (data == nullptr || size == 0) {
    return;
  }
  const auto chunk = Fingerprint128(data, size);
  fingerprint_ = FingerprintCat128(fingerprint_, chunk);
  total_size_ += size;
  ++chunk_count_;
}

TensorRtArtifactFingerprint TensorRtAotFingerprintBuilder::Finish() const {
  if (chunk_count_ == 0) {
    return {};
  }
  auto fingerprint = FingerprintCat128(fingerprint_, total_size_);
  fingerprint = FingerprintCat128(fingerprint, chunk_count_);
  return fingerprint;
}

TensorRtArtifactFingerprint FingerprintTensorRtAotArtifact(const void* data,
                                                           size_t size) {
  if (data == nullptr || size == 0) {
    return {};
  }
  TensorRtAotFingerprintBuilder builder;
  const auto* bytes = static_cast<const uint8_t*>(data);
  for (size_t offset = 0; offset < size;) {
    const size_t chunk_size =
        std::min(kTensorRtAotFingerprintChunkBytes, size - offset);
    builder.Add(bytes + offset, chunk_size);
    offset += chunk_size;
  }
  return builder.Finish();
}

Expected<std::vector<uint8_t>> PackTensorRtAotLocator(
    const TensorRtAotLocator& locator) {
  if (!IsAbsoluteFilePath(locator.path) ||
      absl::StrContains(locator.path, '\0') || locator.artifact_size == 0 ||
      locator.version != kTensorRtAotLocatorVersion ||
      locator.path.size() > std::numeric_limits<uint32_t>::max()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT AOT artifact locator");
  }
  std::vector<uint8_t> out;
  out.reserve(sizeof(uint32_t) * 4 + sizeof(uint64_t) * 5 +
              sizeof(int64_t) * 4 + locator.path.size());
  AppendScalar<uint32_t>(out, kAotLocatorMagic);
  AppendScalar<uint32_t>(out, kTensorRtAotLocatorVersion);
  AppendScalar<uint64_t>(out, locator.artifact_size);
  AppendScalar<uint64_t>(out, locator.fingerprint.low);
  AppendScalar<uint64_t>(out, locator.fingerprint.high);
  LITERT_RETURN_IF_ERROR(AppendString(out, locator.path));
  AppendScalar<uint32_t>(out, locator.file_identity.has_value() ? 1 : 0);
  if (locator.file_identity.has_value()) {
    const auto& identity = *locator.file_identity;
    AppendScalar<uint64_t>(out, identity.device);
    AppendScalar<uint64_t>(out, identity.inode);
    AppendScalar<int64_t>(out, identity.mtime_seconds);
    AppendScalar<int64_t>(out, identity.mtime_nanoseconds);
    AppendScalar<int64_t>(out, identity.ctime_seconds);
    AppendScalar<int64_t>(out, identity.ctime_nanoseconds);
  }
  return out;
}

void PadTensorRtAotLocator(std::vector<uint8_t>& locator) {
  locator.resize((locator.size() + kTensorRtAotLocatorAlignment - 1) /
                     kTensorRtAotLocatorAlignment *
                     kTensorRtAotLocatorAlignment,
                 0);
}

Expected<std::optional<TensorRtAotLocator>> TryParseTensorRtAotLocator(
    const void* data, size_t size) {
  if (data == nullptr || size < sizeof(uint32_t)) {
    return std::optional<TensorRtAotLocator>();
  }
  const auto* cur = static_cast<const uint8_t*>(data);
  const auto* end = cur + size;
  LITERT_ASSIGN_OR_RETURN(uint32_t magic, ReadScalar<uint32_t>(cur, end));
  if (magic != kAotLocatorMagic) {
    return std::optional<TensorRtAotLocator>();
  }
  LITERT_ASSIGN_OR_RETURN(uint32_t version, ReadScalar<uint32_t>(cur, end));
  if (version != 1 && version != kTensorRtAotLocatorVersion) {
    return Error(kLiteRtStatusErrorUnsupportedCompilerVersion,
                 "Unsupported TensorRT AOT locator version");
  }
  TensorRtAotLocator locator;
  locator.version = version;
  LITERT_ASSIGN_OR_RETURN(locator.artifact_size,
                          ReadScalar<uint64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(locator.fingerprint.low,
                          ReadScalar<uint64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(locator.fingerprint.high,
                          ReadScalar<uint64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(locator.path, ReadString(cur, end));
  if (version >= 2) {
    LITERT_ASSIGN_OR_RETURN(uint32_t has_file_identity,
                            ReadScalar<uint32_t>(cur, end));
    if (has_file_identity > 1) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT AOT file identity marker");
    }
    if (has_file_identity != 0) {
      TensorRtAotFileIdentity identity;
      LITERT_ASSIGN_OR_RETURN(identity.device, ReadScalar<uint64_t>(cur, end));
      LITERT_ASSIGN_OR_RETURN(identity.inode, ReadScalar<uint64_t>(cur, end));
      LITERT_ASSIGN_OR_RETURN(identity.mtime_seconds,
                              ReadScalar<int64_t>(cur, end));
      LITERT_ASSIGN_OR_RETURN(identity.mtime_nanoseconds,
                              ReadScalar<int64_t>(cur, end));
      LITERT_ASSIGN_OR_RETURN(identity.ctime_seconds,
                              ReadScalar<int64_t>(cur, end));
      LITERT_ASSIGN_OR_RETURN(identity.ctime_nanoseconds,
                              ReadScalar<int64_t>(cur, end));
      locator.file_identity = identity;
    }
  }
  // What may follow is the padding of a locator handed to LiteRT.
  const bool padding_only =
      static_cast<size_t>(end - cur) < kTensorRtAotLocatorAlignment &&
      std::all_of(cur, end, [](uint8_t byte) { return byte == 0; });
  if (!IsAbsoluteFilePath(locator.path) ||
      absl::StrContains(locator.path, '\0') || locator.artifact_size == 0 ||
      !padding_only) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT AOT artifact locator");
  }
  return std::optional<TensorRtAotLocator>(std::move(locator));
}

Expected<std::vector<uint8_t>> PackTensorRtAotManifest(
    const TensorRtAotManifest& manifest) {
  if (manifest.locators.empty() ||
      manifest.locators.size() > std::numeric_limits<uint32_t>::max() ||
      manifest.call_infos.empty() ||
      manifest.call_infos.size() > std::numeric_limits<uint32_t>::max() ||
      manifest.call_infos.size() != manifest.bytecode_indices.size()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT AOT manifest cardinality");
  }
  size_t reserve_size = sizeof(uint32_t) * 4 + sizeof(uint64_t) * 2;
  for (const auto& locator : manifest.locators) {
    if (locator.empty() ||
        locator.size() > std::numeric_limits<uint32_t>::max() ||
        locator.size() > std::numeric_limits<size_t>::max() - reserve_size) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT AOT manifest locator");
    }
    LITERT_ASSIGN_OR_RETURN(auto parsed, TryParseTensorRtAotLocator(
                                             locator.data(), locator.size()));
    if (!parsed.has_value()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "TensorRT AOT manifest contains non-locator bytecode");
    }
    reserve_size += sizeof(uint32_t) + locator.size();
  }
  for (size_t i = 0; i < manifest.call_infos.size(); ++i) {
    if (manifest.call_infos[i].empty() ||
        manifest.bytecode_indices[i] >= manifest.locators.size() ||
        manifest.call_infos[i].size() > std::numeric_limits<uint32_t>::max() ||
        manifest.call_infos[i].size() >
            std::numeric_limits<size_t>::max() - reserve_size) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT AOT manifest call entry");
    }
    reserve_size += sizeof(uint32_t) * 2 + manifest.call_infos[i].size();
  }

  std::vector<uint8_t> out;
  out.reserve(reserve_size);
  AppendScalar<uint32_t>(out, kAotManifestMagic);
  AppendScalar<uint32_t>(out, kTensorRtAotManifestVersion);
  AppendScalar<uint64_t>(out, manifest.cache_key.low);
  AppendScalar<uint64_t>(out, manifest.cache_key.high);
  AppendScalar<uint32_t>(out, static_cast<uint32_t>(manifest.locators.size()));
  for (const auto& locator : manifest.locators) {
    AppendScalar<uint32_t>(out, static_cast<uint32_t>(locator.size()));
    out.insert(out.end(), locator.begin(), locator.end());
  }
  AppendScalar<uint32_t>(out,
                         static_cast<uint32_t>(manifest.call_infos.size()));
  for (size_t i = 0; i < manifest.call_infos.size(); ++i) {
    LITERT_RETURN_IF_ERROR(AppendString(out, manifest.call_infos[i]));
    AppendScalar<uint32_t>(out, manifest.bytecode_indices[i]);
  }
  return out;
}

Expected<TensorRtAotManifest> ParseTensorRtAotManifest(const void* data,
                                                       size_t size) {
  if (data == nullptr || size == 0) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "TensorRT AOT manifest is empty");
  }
  const auto* cur = static_cast<const uint8_t*>(data);
  const auto* end = cur + size;
  LITERT_ASSIGN_OR_RETURN(uint32_t magic, ReadScalar<uint32_t>(cur, end));
  if (magic != kAotManifestMagic) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT AOT manifest magic");
  }
  LITERT_ASSIGN_OR_RETURN(uint32_t version, ReadScalar<uint32_t>(cur, end));
  if (version != kTensorRtAotManifestVersion) {
    return Error(kLiteRtStatusErrorUnsupportedCompilerVersion,
                 "Unsupported TensorRT AOT manifest version");
  }
  TensorRtAotManifest manifest;
  LITERT_ASSIGN_OR_RETURN(manifest.cache_key.low,
                          ReadScalar<uint64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(manifest.cache_key.high,
                          ReadScalar<uint64_t>(cur, end));
  LITERT_ASSIGN_OR_RETURN(uint32_t locator_count,
                          ReadScalar<uint32_t>(cur, end));
  if (locator_count == 0 ||
      locator_count > static_cast<size_t>(end - cur) / sizeof(uint32_t)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT AOT manifest locator count");
  }
  manifest.locators.reserve(locator_count);
  for (uint32_t i = 0; i < locator_count; ++i) {
    LITERT_ASSIGN_OR_RETURN(uint32_t locator_size,
                            ReadScalar<uint32_t>(cur, end));
    if (locator_size == 0 || locator_size > static_cast<size_t>(end - cur)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Truncated TensorRT AOT manifest locator");
    }
    std::vector<uint8_t> locator(cur, cur + locator_size);
    cur += locator_size;
    LITERT_ASSIGN_OR_RETURN(auto parsed, TryParseTensorRtAotLocator(
                                             locator.data(), locator.size()));
    if (!parsed.has_value()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "TensorRT AOT manifest contains non-locator bytecode");
    }
    manifest.locators.push_back(std::move(locator));
  }
  LITERT_ASSIGN_OR_RETURN(uint32_t call_count, ReadScalar<uint32_t>(cur, end));
  if (call_count == 0 ||
      call_count > static_cast<size_t>(end - cur) / (sizeof(uint32_t) * 2)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT AOT manifest call count");
  }
  manifest.call_infos.reserve(call_count);
  manifest.bytecode_indices.reserve(call_count);
  for (uint32_t i = 0; i < call_count; ++i) {
    LITERT_ASSIGN_OR_RETURN(auto call_info, ReadString(cur, end));
    LITERT_ASSIGN_OR_RETURN(uint32_t bytecode_index,
                            ReadScalar<uint32_t>(cur, end));
    if (call_info.empty() || bytecode_index >= manifest.locators.size()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid TensorRT AOT manifest call entry");
    }
    manifest.call_infos.push_back(std::move(call_info));
    manifest.bytecode_indices.push_back(bytecode_index);
  }
  if (cur != end) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Unexpected trailing TensorRT AOT manifest data");
  }
  return manifest;
}

Expected<TensorRtBytecode> ParseTensorRtBytecode(const void* data, size_t size,
                                                 const char* function_name) {
  if (data == nullptr || size == 0) {
    return Error(kLiteRtStatusErrorInvalidArgument, "Bytecode is empty");
  }
  const auto* cur = static_cast<const uint8_t*>(data);
  const auto* end = cur + size;

  LITERT_ASSIGN_OR_RETURN(uint32_t magic, ReadScalar<uint32_t>(cur, end));
  if (magic != kMagic) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Invalid TensorRT bytecode magic");
  }
  LITERT_ASSIGN_OR_RETURN(uint32_t version, ReadScalar<uint32_t>(cur, end));
  if (version != kTensorRtBytecodeVersion &&
      version != kTensorRtBytecodeVersionWithTrtLlmHead &&
      version != kTensorRtBytecodeVersionWithTypedHead &&
      version != kTensorRtBytecodeVersionWithSharedWeights &&
      version != kTensorRtBytecodeVersionWithWeightStore &&
      version != kTensorRtBytecodeVersionWithStepFeed &&
      version != kTensorRtBytecodeVersionWithPerLayerFeed &&
      version != kTensorRtBytecodeVersionWithFeedTableFormat &&
      version != kTensorRtBytecodeVersionWithFlags) {
    return Error(kLiteRtStatusErrorUnsupportedCompilerVersion,
                 "Unsupported TensorRT bytecode version");
  }
  if (version >= kTensorRtBytecodeVersionWithSharedWeights &&
      version <= kTensorRtBytecodeVersionWithFeedTableFormat) {
    return ParseSharedWeightBundle(cur, end, function_name, version);
  }

  TensorRtBytecode bytecode;
  bytecode.version = version;
  LITERT_ASSIGN_OR_RETURN(bytecode.function_name, ReadString(cur, end));
  LITERT_ASSIGN_OR_RETURN(bytecode.input_names, ReadStringVector(cur, end));
  LITERT_ASSIGN_OR_RETURN(bytecode.output_names, ReadStringVector(cur, end));
  LITERT_ASSIGN_OR_RETURN(uint64_t engine_size_u64,
                          ReadScalar<uint64_t>(cur, end));
  if (engine_size_u64 > static_cast<uint64_t>(end - cur)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Truncated TensorRT engine payload");
  }
  bytecode.engine_data = cur;
  bytecode.engine_size = static_cast<size_t>(engine_size_u64);
  cur += bytecode.engine_size;
  if (version == kTensorRtBytecodeVersionWithFlags) {
    LITERT_ASSIGN_OR_RETURN(uint32_t flags, ReadScalar<uint32_t>(cur, end));
    if ((flags & ~kTensorRtBytecodeKnownFlags) != 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Unknown TensorRT bytecode flags");
    }
    bytecode.flags = flags;
  }
  if (version == kTensorRtBytecodeVersionWithTrtLlmHead ||
      version == kTensorRtBytecodeVersionWithTypedHead) {
    TensorRtLlmHead head;
    LITERT_ASSIGN_OR_RETURN(head.hidden_output_port,
                            ReadScalar<uint32_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(head.logits_output_port,
                            ReadScalar<uint32_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(head.k, ReadScalar<uint32_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(head.n, ReadScalar<uint32_t>(cur, end));
    LITERT_ASSIGN_OR_RETURN(head.soft_cap, ReadScalar<float>(cur, end));
    if (version == kTensorRtBytecodeVersionWithTrtLlmHead) {
      head.weight_format =
          TensorRtLlmHeadWeightFormat::kInt4ColumnMajorInterleaved;
    } else {
      LITERT_ASSIGN_OR_RETURN(uint32_t weight_format,
                              ReadScalar<uint32_t>(cur, end));
      head.weight_format =
          static_cast<TensorRtLlmHeadWeightFormat>(weight_format);
    }
    LITERT_ASSIGN_OR_RETURN(uint64_t weight_size,
                            ReadScalar<uint64_t>(cur, end));
    if (weight_size > static_cast<uint64_t>(end - cur)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Truncated TensorRT-LLM head weights");
    }
    head.packed_weights = cur;
    head.packed_weights_size = static_cast<size_t>(weight_size);
    cur += head.packed_weights_size;
    LITERT_ASSIGN_OR_RETURN(uint64_t scale_size,
                            ReadScalar<uint64_t>(cur, end));
    if (scale_size > static_cast<uint64_t>(end - cur)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Truncated TensorRT-LLM head scales");
    }
    head.bf16_scales = cur;
    head.bf16_scales_size = static_cast<size_t>(scale_size);
    cur += head.bf16_scales_size;
    LITERT_RETURN_IF_ERROR(ValidateTrtLlmHead(head, bytecode.output_names));
    bytecode.trtllm_head = head;
  }
  if (cur != end) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Unexpected trailing TensorRT bytecode data");
  }
  return bytecode;
}

}  // namespace litert::nvidia
