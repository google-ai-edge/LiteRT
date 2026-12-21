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

// End-to-end compilation tests for the Qualcomm compiler plugin.
//
// Each test compiles one model on the host with one set of Qualcomm options,
// then runs a list of checks on the result (the context binaries and any files
// the compiler wrote). The tests are listed in `CompilerTestCases()`; to add a
// test, add a case there, reusing the existing checks or adding a new `Check`
// factory below.

#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>  // NOLINT
#include <fstream>
#include <functional>
#include <optional>
#include <ostream>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_qualcomm_options.h"
#include "litert/test/load_test_model.h"
#include "litert/test/matchers.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/cc/litert_compiler_plugin.h"
#include "litert/vendors/qualcomm/core/common.h"
#include "litert/vendors/qualcomm/qnn_manager.h"
#include "HTP/QnnHtpSystemContext.h"  // from @qairt
#include "QnnCommon.h"  // from @qairt
#include "QnnTypes.h"  // from @qairt
#include "System/QnnSystemContext.h"  // from @qairt

namespace litert {
namespace {

using ::litert::qualcomm::QualcommOptions;
using Backend = QualcommOptions::Backend;

// Path to the x86_64 build of ExampleOpPackage (libQnnExampleOpPackage.so). The
// BUILD target sets it when the package is available; cases that need it are
// skipped otherwise.
constexpr char kExampleOpPackageEnv[] = "LITERT_QNN_EXAMPLE_OP_PACKAGE";
// libQnnLpai.so loads this library by name to prepare an LPAI v6 graph. Cases
// that need it are skipped if it is not on the library search path.
constexpr char kLpaiPrepareLib[] = "libQnnLpaiPrepare_v6.so";

// Host resources a test case needs.
enum class Requirement {
  kExampleOpPackage,
  kLpaiHostLibs,
};

// Everything a test case produces, passed to its checks.
struct CompileOutput {
  // Scratch directory of the test case. Output directories (DLC, schematic,
  // LPAI dumps) are created under it.
  std::filesystem::path work_dir;
  // One context binary per byte code module of the compiled result.
  std::vector<std::string> context_binaries;
};

// A check runs gtest assertions against the compile output.
using Check = std::function<void(const CompileOutput&)>;

// Sets a case's Qualcomm options. `work_dir` is the case's scratch directory.
using ConfigureFn = std::function<void(QualcommOptions& options,
                                       const std::filesystem::path& work_dir)>;

struct CompilerTestCase {
  CompilerTestCase(std::string name, Backend backend, std::string soc_model,
                   std::string model)
      : name(std::move(name)),
        backend(backend),
        soc_model(std::move(soc_model)),
        model(std::move(model)) {}

  CompilerTestCase& Configure(ConfigureFn fn) {
    configure = std::move(fn);
    return *this;
  }
  CompilerTestCase& Expect(Check check) {
    checks.push_back(std::move(check));
    return *this;
  }
  CompilerTestCase& Requires(Requirement requirement) {
    requirements.push_back(requirement);
    return *this;
  }

  // Test name suffix, e.g. "HtpClassicCnn".
  std::string name;
  Backend backend;
  // SoC model (HTP) or LPAI hardware version, as passed to the compiler.
  std::string soc_model;
  // Model file in litert/test/testdata.
  std::string model;
  ConfigureFn configure;
  std::vector<Check> checks;
  std::vector<Requirement> requirements;
};

// Prints the case name instead of the bytes of the struct in test output.
void PrintTo(const CompilerTestCase& test_case, std::ostream* os) {
  *os << test_case.name;
}

// Returns the value of environment variable `name`, or "" if it is not set.
std::string GetEnv(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr ? "" : value;
}

// -----------------------------------------------------------------------------
// Checks
// -----------------------------------------------------------------------------

// The compiler produced at least one context binary, and none is empty.
Check ContextBinariesAreNotEmpty() {
  return [](const CompileOutput& output) {
    ASSERT_FALSE(output.context_binaries.empty());
    for (const auto& context_binary : output.context_binaries) {
      EXPECT_FALSE(context_binary.empty());
    }
  };
}

// `relative_path` exists under the case's scratch directory.
Check FileExists(std::string relative_path) {
  return [relative_path = std::move(relative_path)](
             const CompileOutput& output) {
    const auto path = output.work_dir / relative_path;
    EXPECT_TRUE(std::filesystem::exists(path)) << path;
  };
}

// Some file with extension `extension` (e.g. ".eaix") exists anywhere under
// `relative_dir` of the case's scratch directory.
Check FileWithExtensionExistsUnder(std::string relative_dir,
                                   std::string extension) {
  return [relative_dir = std::move(relative_dir),
          extension = std::move(extension)](const CompileOutput& output) {
    const auto dir = output.work_dir / relative_dir;
    std::error_code ec;
    ASSERT_TRUE(std::filesystem::is_directory(dir, ec)) << dir;
    bool found = false;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(dir, ec)) {
      if (entry.is_regular_file() && entry.path().extension() == extension) {
        found = true;
        break;
      }
    }
    EXPECT_TRUE(found) << "No " << extension << " file under " << dir;
  };
}

// Every graph of every HTP context binary was prepared with the given VTCM
// size and number of HVX threads, as reported by the QNN System API.
Check HtpGraphsPreparedWith(uint32_t vtcm_size_mb, uint64_t num_hvx_threads) {
  return [=](const CompileOutput& output) {
    ::qnn::Options qnn_options;
    qnn_options.SetBackendType(::qnn::BackendType::kHtpBackend);
    LITERT_ASSERT_OK_AND_ASSIGN(auto qnn_manager,
                                qnn::QnnManager::Create(qnn_options));
    ASSERT_FALSE(output.context_binaries.empty());
    for (const auto& context_binary : output.context_binaries) {
      LITERT_ASSERT_OK_AND_ASSIGN(auto system_context,
                                  qnn_manager->CreateSystemContextHandle());
      const QnnSystemContext_BinaryInfo_t* binary_info = nullptr;
      Qnn_ContextBinarySize_t binary_info_size = 0;
      ASSERT_EQ(qnn_manager->SystemApi()->systemContextGetBinaryInfo(
                    system_context.get(),
                    const_cast<char*>(context_binary.data()),
                    context_binary.size(), &binary_info, &binary_info_size),
                QNN_SUCCESS);
      ASSERT_NE(binary_info, nullptr);
      ASSERT_EQ(binary_info->version, QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3)
          << "Graph blob info needs context binary info v3.";
      const auto& context_info = binary_info->contextBinaryInfoV3;
      ASSERT_GT(context_info.numGraphs, 0u);
      for (uint32_t i = 0; i < context_info.numGraphs; ++i) {
        const QnnSystemContext_GraphInfo_t& graph = context_info.graphs[i];
        ASSERT_EQ(graph.version, QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3);
        const auto& graph_info = graph.graphInfoV3;
        SCOPED_TRACE(graph_info.graphName);
        ASSERT_NE(graph_info.graphBlobInfo, nullptr);
        ASSERT_GE(graph_info.graphBlobInfoSize,
                  sizeof(QnnHtpSystemContext_GraphBlobInfo_t));
        const auto* blob_info =
            static_cast<const QnnHtpSystemContext_GraphBlobInfo_t*>(
                graph_info.graphBlobInfo);
        ASSERT_EQ(blob_info->version,
                  QNN_SYSTEM_CONTEXT_HTP_GRAPH_INFO_BLOB_VERSION_V1);
        // QnnHtpSystemContext.h documents vtcmSize in MB, but the SDK reports
        // it in bytes.
        EXPECT_EQ(blob_info->contextBinaryGraphBlobInfoV1.vtcmSize,
                  vtcm_size_mb * 1024 * 1024);
        EXPECT_EQ(blob_info->contextBinaryGraphBlobInfoV1.numHvxThreads,
                  num_hvx_threads);
      }
    }
  };
}

// -----------------------------------------------------------------------------
// Test cases
// -----------------------------------------------------------------------------

// SoC ID of SM8650, which has 8 MB of VTCM and 6 HVX threads, so the custom
// VTCM / HVX settings below are within its limits.
constexpr char kHtpSocModel[] = "57";
constexpr char kLpaiSocModel[] = "v6";

std::vector<CompilerTestCase> CompilerTestCases() {
  std::vector<CompilerTestCase> cases;

  // HTP.
  cases.push_back(CompilerTestCase("HtpClassicCnn", Backend::kHtp,
                                   kHtpSocModel, "mobilenet_v2_1.0_224.tflite")
                      .Expect(ContextBinariesAreNotEmpty()));

  cases.push_back(
      CompilerTestCase("HtpCustomOp", Backend::kHtp, kHtpSocModel,
                       "example_custom_op.tflite")
          .Requires(Requirement::kExampleOpPackage)
          .Configure([](QualcommOptions& options,
                        const std::filesystem::path&) {
            QualcommOptions::CustomOpPackage package;
            package.name = "ExampleOpPackage";
            package.interface_provider = "ExampleOpPackageInterfaceProvider";
            package.compile_package_path =
                std::filesystem::absolute(GetEnv(kExampleOpPackageEnv))
                    .string();
            package.target = "HTP";
            ASSERT_EQ(options.SetCustomOpPackage(package), kLiteRtStatusOk);
          })
          .Expect(ContextBinariesAreNotEmpty()));

  cases.push_back(
      CompilerTestCase("HtpVtcm6MbHvx3", Backend::kHtp, kHtpSocModel,
                       "one_mul.tflite")
          .Configure(
              [](QualcommOptions& options, const std::filesystem::path&) {
                options.SetVtcmSize(6);
                options.SetNumHvxThreads(3);
              })
          .Expect(ContextBinariesAreNotEmpty())
          .Expect(HtpGraphsPreparedWith(/*vtcm_size_mb=*/6,
                                        /*num_hvx_threads=*/3)));

  cases.push_back(
      CompilerTestCase("HtpDlc", Backend::kHtp, kHtpSocModel, "one_mul.tflite")
          .Configure(
              [](QualcommOptions& options, const std::filesystem::path& dir) {
                options.SetDlcDir((dir / "dlc").string());
              })
          .Expect(FileExists("dlc/qnn_partition_0.dlc")));

  cases.push_back(
      CompilerTestCase("HtpSchematic", Backend::kHtp, kHtpSocModel,
                       "one_mul.tflite")
          .Configure(
              [](QualcommOptions& options, const std::filesystem::path& dir) {
                options.SetSchematicDir((dir / "schematic").string());
              })
          .Expect(ContextBinariesAreNotEmpty())
          .Expect(FileExists("schematic/qnn_partition_0_schematic.bin")));

  // LPAI.
  cases.push_back(CompilerTestCase("LpaiCnn", Backend::kLpai, kLpaiSocModel,
                                   "tiny_quantized_cnn.tflite")
                      .Requires(Requirement::kLpaiHostLibs)
                      .Expect(ContextBinariesAreNotEmpty()));

  cases.push_back(
      CompilerTestCase("LpaiEaix", Backend::kLpai, kLpaiSocModel,
                       "tiny_quantized_cnn.tflite")
          .Requires(Requirement::kLpaiHostLibs)
          .Configure(
              [](QualcommOptions& options, const std::filesystem::path& dir) {
                // LiteRT passes this JSON file as is to the LPAI backend's
                // custom prepare config.
                const auto config_path = dir / "lpai_prepare_config.json";
                std::ofstream config(config_path);
                config << R"({"dump_dir": ")" << (dir / "lpai_dump").string()
                       << R"(", "eaix_dump": true})";
                config.close();
                ASSERT_TRUE(config.good());
                options.SetLpaiPrepareConfig(config_path.string());
              })
          .Expect(ContextBinariesAreNotEmpty())
          .Expect(FileWithExtensionExistsUnder("lpai_dump", ".eaix")));

  return cases;
}

// -----------------------------------------------------------------------------
// Test driver
// -----------------------------------------------------------------------------

// Returns why `requirement` is not met, or nullopt if it is.
std::optional<std::string> MissingRequirement(Requirement requirement) {
  switch (requirement) {
    case Requirement::kExampleOpPackage:
      if (GetEnv(kExampleOpPackageEnv).empty()) {
        return absl::StrCat(kExampleOpPackageEnv, " is not set");
      }
      return std::nullopt;
    case Requirement::kLpaiHostLibs:
      if (void* lib = dlopen(kLpaiPrepareLib, RTLD_LAZY | RTLD_LOCAL); lib) {
        dlclose(lib);
        return std::nullopt;
      }
      return absl::StrCat(kLpaiPrepareLib, " is not available: ", dlerror());
  }
  return "Unknown requirement";
}

// Sets the current working directory to `dir` for the object's lifetime. The
// QNN SDK writes schematic files to the current directory before the plugin
// moves them.
class ScopedCurrentPath {
 public:
  explicit ScopedCurrentPath(const std::filesystem::path& dir) {
    original_ = std::filesystem::current_path(ec_);
    if (!ec_) {
      std::filesystem::current_path(dir, ec_);
    }
  }
  ~ScopedCurrentPath() {
    std::error_code ec;
    std::filesystem::current_path(original_, ec);
  }
  const std::error_code& error() const { return ec_; }

 private:
  std::filesystem::path original_;
  std::error_code ec_;
};

class QnnCompilerE2eTest
    : public ::testing::TestWithParam<CompilerTestCase> {};

TEST_P(QnnCompilerE2eTest, Compile) {
  const CompilerTestCase& test_case = GetParam();
  for (const Requirement requirement : test_case.requirements) {
    if (auto missing = MissingRequirement(requirement); missing) {
      GTEST_SKIP() << *missing;
    }
  }

  CompileOutput output;
  output.work_dir =
      std::filesystem::path(::testing::TempDir()) / test_case.name;
  std::filesystem::remove_all(output.work_dir);
  ASSERT_TRUE(std::filesystem::create_directories(output.work_dir));

  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(auto& qnn_options,
                              options.GetOptions<QualcommOptions>());
  qnn_options.SetLogLevel(QualcommOptions::LogLevel::kError);
  qnn_options.SetBackend(test_case.backend);
  if (test_case.backend == Backend::kLpai) {
    // The LPAI backend only supports raw graph I/O tensors on x86_64.
    qnn_options.SetGraphIOTensorMemType(
        QualcommOptions::GraphIOTensorMemType::kRaw);
  }
  if (test_case.configure) {
    test_case.configure(qnn_options, output.work_dir);
    if (HasFatalFailure()) return;
  }

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_options,
      internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto plugin,
      StaticallyLinkedPlugin::Create(LrtGetCompilerContext(), /*env=*/nullptr,
                                     litert_options.get()));
  auto model = testing::LoadTestFileModel(test_case.model);

  LiteRtCompiledResult compiled = nullptr;
  {
    ScopedCurrentPath current_path(output.work_dir);
    ASSERT_FALSE(current_path.error()) << current_path.error().message();
    LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
        plugin.Get(), test_case.soc_model.c_str(), model.Get(), &compiled));
  }
  ASSERT_NE(compiled, nullptr);
  absl::Cleanup destroy_compiled = [&] {
    plugin.Api()->destroy_compiled_result(compiled);
  };

  LiteRtParamIndex num_byte_code = 0;
  LITERT_ASSERT_OK(
      plugin.Api()->get_compiled_result_num_byte_code(compiled, &num_byte_code));
  for (LiteRtParamIndex i = 0; i < num_byte_code; ++i) {
    const void* byte_code = nullptr;
    size_t byte_code_size = 0;
    LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_byte_code(
        compiled, i, &byte_code, &byte_code_size));
    output.context_binaries.emplace_back(static_cast<const char*>(byte_code),
                                         byte_code_size);
  }

  for (const Check& check : test_case.checks) {
    check(output);
  }
}

INSTANTIATE_TEST_SUITE_P(
    QnnCompilerE2eTests, QnnCompilerE2eTest,
    ::testing::ValuesIn(CompilerTestCases()),
    [](const ::testing::TestParamInfo<CompilerTestCase>& info) {
      return info.param.name;
    });

}  // namespace
}  // namespace litert
