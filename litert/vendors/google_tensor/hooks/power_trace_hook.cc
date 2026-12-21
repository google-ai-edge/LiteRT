#include "litert/vendors/google_tensor/hooks/power_trace_hook.h"

#ifndef _WIN32
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/vendors/google_tensor/hooks/hooks_utils.h"

namespace litert::google_tensor {
namespace {

constexpr absl::string_view kTpuSubsystemName = "TPU";
constexpr absl::string_view kDumpPowerMetricsTrue = "dump_power_metrics:true";
constexpr absl::string_view kPowerDumpPathKey = "power_dump_path:\"";

#ifndef _WIN32

// TODO(b/596183140): Remove opt-out once libperfetto_android_internal.so is
// built with CFI.
template <typename Ret, typename... Args>
ABSL_ATTRIBUTE_NO_SANITIZE_CFI Ret CallUncheckedDlsym(Ret (*fn)(Args...),
                                                      Args... args) {
  return fn(args...);
}

absl::string_view SafeDlError() {
  const char* error = dlerror();
  return error != nullptr ? absl::string_view(error) : "unknown dl error";
}

template <typename Fn>
absl::StatusOr<Fn> LoadSymbol(void* handle, const char* name) {
  auto fn = reinterpret_cast<Fn>(dlsym(handle, name));
  if (fn == nullptr) {
    return absl::InternalError(
        absl::StrCat("Failed to load ", name, ": ", SafeDlError()));
  }
  return fn;
}

#endif  // !_WIN32

}  // namespace

// Reads On-Device Power Monitor (ODPM) TPU subsystem energy via Android's
// libperfetto_android_internal.so PowerStats HAL proxy.
// Not thread-safe (Perfetto's PowerStats proxy functions are not thread-safe).
class TpuPowerReader final {
 public:
#ifdef _WIN32
  static absl::StatusOr<std::unique_ptr<TpuPowerReader>> Create() {
    return absl::UnimplementedError(
        "ODPM power reading is not supported on Windows");
  }

  absl::StatusOr<uint64_t> ReadEnergyUWs() {
    return absl::UnimplementedError(
        "ODPM power reading is not supported on Windows");
  }
#else
  static absl::StatusOr<std::unique_ptr<TpuPowerReader>> Create() {
    DlHandle hal_handle(dlopen(kOdpmHalPath, RTLD_NOW));
    if (!hal_handle) {
      return absl::InternalError(absl::StrCat(
          "Failed to load PowerStats HAL '", kOdpmHalPath, "': ",
          SafeDlError()));
    }

    absl::StatusOr<GetAvailableRailsFn> get_available_rails =
        LoadSymbol<GetAvailableRailsFn>(hal_handle.get(), "GetAvailableRails");
    if (!get_available_rails.ok()) return get_available_rails.status();

    absl::StatusOr<GetRailEnergyDataFn> get_rail_energy_data =
        LoadSymbol<GetRailEnergyDataFn>(hal_handle.get(), "GetRailEnergyData");
    if (!get_rail_energy_data.ok()) return get_rail_energy_data.status();

    std::vector<RailDescriptor> rail_descriptors(kMaxNumRails);
    size_t num_rails = rail_descriptors.size();
    if (!CallUncheckedDlsym(*get_available_rails, rail_descriptors.data(),
                            &num_rails)) {
      return absl::InternalError("Failed to get available ODPM rails");
    }
    if (num_rails > rail_descriptors.size()) {
      return absl::InternalError(
          absl::StrCat("GetAvailableRails returned rail count ", num_rails,
                       " exceeding buffer capacity ", rail_descriptors.size()));
    }

    std::vector<uint32_t> tpu_rail_ids;
    for (size_t i = 0; i < num_rails; ++i) {
      const RailDescriptor& desc = rail_descriptors[i];
      const char* nul = static_cast<const char*>(
          std::memchr(desc.subsys_name, '\0', sizeof(desc.subsys_name)));
      const size_t name_len = nul != nullptr
                                  ? static_cast<size_t>(nul - desc.subsys_name)
                                  : sizeof(desc.subsys_name);
      if (absl::string_view(desc.subsys_name, name_len) == kTpuSubsystemName) {
        tpu_rail_ids.push_back(desc.index);
      }
    }
    if (tpu_rail_ids.empty()) {
      return absl::NotFoundError("ODPM subsystem not found: TPU");
    }

    return absl::WrapUnique(new TpuPowerReader(
        std::move(hal_handle), *get_rail_energy_data, std::move(tpu_rail_ids)));
  }

  TpuPowerReader(const TpuPowerReader&) = delete;
  TpuPowerReader& operator=(const TpuPowerReader&) = delete;

  // Returns accumulated TPU energy consumed in microwatt-seconds (uWs) since
  // device boot across all TPU rails.
  absl::StatusOr<uint64_t> ReadEnergyUWs() {
    std::vector<RailEnergyData> rail_energy_data(kMaxNumRails);
    size_t num_rails = rail_energy_data.size();
    if (!CallUncheckedDlsym(get_rail_energy_data_, rail_energy_data.data(),
                            &num_rails)) {
      return absl::InternalError("Failed to get ODPM rail energy data");
    }
    if (num_rails > rail_energy_data.size()) {
      return absl::InternalError(
          absl::StrCat("GetRailEnergyData returned rail count ", num_rails,
                       " exceeding buffer capacity ", rail_energy_data.size()));
    }
    rail_energy_data.resize(num_rails);

    uint64_t total_energy_uws = 0;
    for (uint32_t rail_id : tpu_rail_ids_) {
      const auto it = std::find_if(
          rail_energy_data.begin(), rail_energy_data.end(),
          [rail_id](const RailEnergyData& entry) {
            return entry.index == rail_id;
          });
      if (it == rail_energy_data.end()) {
        return absl::InternalError(
            absl::StrCat("ODPM energy data missing for rail ID ", rail_id));
      }
      total_energy_uws += it->energy;
    }
    return total_energy_uws;
  }

 private:
  static constexpr char kOdpmHalPath[] = "libperfetto_android_internal.so";
  // Matches Perfetto's AndroidPowerDataSource buffer size.
  static constexpr size_t kMaxNumRails = 32;

  // Matches Android's libperfetto_android_internal.so RailDescriptor ABI.
  struct RailDescriptor {
    uint32_t index = 0;
    char rail_name[64] = {};
    char subsys_name[64] = {};
    uint32_t sampling_rate = 0;
  };

  // Matches Android's libperfetto_android_internal.so RailEnergyData ABI.
  struct RailEnergyData {
    uint32_t index = 0;
    uint64_t timestamp = 0;
    uint64_t energy = 0;
  };

  struct DlCloseDeleter {
    void operator()(void* handle) const { dlclose(handle); }
  };

  using DlHandle = std::unique_ptr<void, DlCloseDeleter>;
  using GetAvailableRailsFn = bool (*)(RailDescriptor*, size_t*);
  using GetRailEnergyDataFn = bool (*)(RailEnergyData*, size_t*);

  TpuPowerReader(DlHandle hal_handle, GetRailEnergyDataFn get_rail_energy_data,
                 std::vector<uint32_t> tpu_rail_ids)
      : hal_handle_(std::move(hal_handle)),
        get_rail_energy_data_(get_rail_energy_data),
        tpu_rail_ids_(std::move(tpu_rail_ids)) {}

  DlHandle hal_handle_;
  GetRailEnergyDataFn get_rail_energy_data_;
  std::vector<uint32_t> tpu_rail_ids_;
#endif  // _WIN32
};

struct PowerTraceContext {
  std::unique_ptr<TpuPowerReader> power_reader;
  std::optional<uint64_t> start_energy = std::nullopt;
  std::optional<std::string> power_dump_path = std::nullopt;
  bool dump_power_metrics = false;
  int inference_count = 0;
  bool initialized = false;
};

namespace {

void ParsePowerTraceConfig(absl::string_view input,
                           PowerTraceContext* context) {
  if (absl::StrContains(input, kDumpPowerMetricsTrue)) {
    context->dump_power_metrics = true;
  }

  const size_t path_pos = input.find(kPowerDumpPathKey);
  if (path_pos != absl::string_view::npos) {
    const size_t start = path_pos + kPowerDumpPathKey.length();
    const size_t end = input.find('"', start);
    if (end != absl::string_view::npos) {
      context->power_dump_path = std::string(input.substr(start, end - start));
    }
  }
}

// Initializes TpuPowerReader and captures the baseline TPU energy reading once
// per session.
absl::Status InitializeSessionBaselineEnergy(PowerTraceContext* context) {
  absl::StatusOr<std::unique_ptr<TpuPowerReader>> power_reader =
      TpuPowerReader::Create();
  if (!power_reader.ok()) {
    return power_reader.status();
  }
  absl::StatusOr<uint64_t> start_energy = (*power_reader)->ReadEnergyUWs();
  if (!start_energy.ok()) {
    return start_energy.status();
  }
  context->power_reader = std::move(*power_reader);
  context->start_energy = *start_energy;
  return absl::OkStatus();
}

// Logs and optionally writes the aggregated TPU energy metrics to disk.
void DumpPowerMetrics(const PowerTraceContext& context,
                      uint64_t total_energy_uj) {
  const int count = context.inference_count;
  const double avg_energy_uj = static_cast<double>(total_energy_uj) / count;

  const std::string output = absl::StrFormat(
      "Average TPU Energy consumed per inference(uJ): %.3f\n"
      "Total Energy (uJ): %llu\n"
      "Inference count: %d\n",
      avg_energy_uj, total_energy_uj, count);

  LITERT_LOG(LITERT_INFO, "Power hook has generated following data:\n%s",
             output.c_str());

  if (context.power_dump_path.has_value() &&
      !context.power_dump_path->empty()) {
    std::ofstream outfile(*context.power_dump_path);
    if (outfile.is_open()) {
      outfile << output;
      outfile.close();
      LITERT_LOG(LITERT_INFO, "Google TensorHook: Power metrics dumped to %s",
                 context.power_dump_path->c_str());
    }
  }
}

}  // namespace

PowerTraceContext* CreatePowerTraceContext() { return new PowerTraceContext(); }

void DestroyPowerTraceContext(PowerTraceContext* context) { delete context; }

void HandlePowerRuntimeStart(PowerTraceContext* context) {
  if (!context || context->initialized) return;

  context->initialized = true;
  const std::string input = GetVendorHookArgsConfig();
  if (!input.empty()) {
    ParsePowerTraceConfig(input, context);
  }
  if (!context->dump_power_metrics) return;

  if (absl::Status status = InitializeSessionBaselineEnergy(context);
      !status.ok()) {
    LITERT_LOG(LITERT_ERROR,
               "Google TensorHook failed HandlePowerRuntimeStart: %s",
               std::string(status.message()).c_str());
  }
}

void HandlePowerRuntimeStop(PowerTraceContext* context) {
  if (!context || !context->dump_power_metrics) return;

  if (context->start_energy.has_value()) {
    context->inference_count++;
  }
}

void HandlePowerStopAndProcess(PowerTraceContext* context) {
  if (!context) return;
  if (context->dump_power_metrics) {
    if (context->start_energy.has_value() && context->inference_count > 0 &&
        context->power_reader) {
      absl::StatusOr<uint64_t> end_energy =
          context->power_reader->ReadEnergyUWs();
      if (!end_energy.ok()) {
        LITERT_LOG(LITERT_ERROR,
                   "Google TensorHook failed final ODPM energy read: %s",
                   std::string(end_energy.status().message()).c_str());
      } else if (*end_energy < *context->start_energy) {
        LITERT_LOG(
            LITERT_ERROR,
            "Google TensorHook: Final energy (%llu) is less than start energy "
            "(%llu)",
            static_cast<unsigned long long>(*end_energy),
            static_cast<unsigned long long>(*context->start_energy));
      } else {
        DumpPowerMetrics(*context, *end_energy - *context->start_energy);
      }
    } else {
      LITERT_LOG(LITERT_WARNING,
                 "Google TensorHook: Skipping power metrics dump due to failed "
                 "ODPM energy reads or zero recorded inferences (count=%d).",
                 context->inference_count);
    }
  }

  // Resets session state on the context.
  context->power_reader.reset();
  context->start_energy = std::nullopt;
  context->inference_count = 0;
  context->power_dump_path = std::nullopt;
  context->dump_power_metrics = false;
  context->initialized = false;
}

}  // namespace litert::google_tensor
