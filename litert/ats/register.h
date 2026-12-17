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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_ATS_REGISTER_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_ATS_REGISTER_H_

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/ats/common.h"
#include "litert/ats/configure.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/cc/internal/litert_detail.h"
#include "litert/cc/internal/litert_rng.h"
#include "litert/cc/litert_expected.h"
#include "litert/core/filesystem.h"
#include "litert/test/generators/generators.h"

namespace litert::testing {

// Groups multiple Fixture instances that share the same normalized name
// (suite, test) under a single GTest test case while running each Fixture's
// full SetUp/TestBody/TearDown lifecycle and individual Capture::Entry
// reporting.
template <typename Fixture>
class TestGroup : public ::testing::Test {
 public:
  static void Register(std::unique_ptr<Fixture> test, const AtsConf& conf,
                       const TestNames& names) {
    const std::string key =
        absl::StrFormat("%p/%s/%s", &conf, names.suite, names.test);
    auto& group = GetRegistry()[key];
    if (group == nullptr) {
      group = new TestGroup();
      ::testing::RegisterTest(names.suite.c_str(), names.test.c_str(), nullptr,
                              nullptr, __FILE__, __LINE__,
                              [group]() -> ::testing::Test* { return group; });
    }
    group->tests_.push_back(std::move(test));
  }

  void TestBody() override {
    const size_t total = tests_.size();
    size_t active = 0;
    size_t passed = 0;
    const auto* result =
        ::testing::UnitTest::GetInstance()->current_test_info()->result();
    for (auto& test : tests_) {
      ::testing::ScopedTrace trace(__FILE__, __LINE__, test->names_.desc);
      const int parts_before = result->total_part_count();
      test->SetUp();
      test->has_failure_ = result->total_part_count() > parts_before;
      if (!test->names_.should_skip) {
        ++active;
        if (!test->has_failure_) {
          test->TestBody();
          test->has_failure_ = result->total_part_count() > parts_before;
        }
        if (!test->has_failure_) {
          ++passed;
        }
      }
      test->TearDown();
      test.reset();
    }
    const size_t skipped = total - active;
    RecordProperty("subtests_passed",
                   skipped == 0 ? absl::StrFormat("%zu/%zu", passed, active)
                                : absl::StrFormat("%zu/%zu (%zu skipped)",
                                                  passed, active, skipped));
    if (active == 0) {
      GTEST_SKIP() << absl::StrFormat(
          "Filtered by dont_register (%zu subtests skipped)", total);
    }
  }

 private:
  static absl::flat_hash_map<std::string, TestGroup*>& GetRegistry() {
    static auto* registry = new absl::flat_hash_map<std::string, TestGroup*>();
    return *registry;
  }

  std::vector<std::unique_ptr<Fixture>> tests_;
};

// Gets the names of a potential future test case after consulting the options.
// Only increments test_id if a name is returned.
template <typename... Args>
std::optional<TestNames> NamesForNextTest(size_t& test_id,
                                          const AtsConf& options,
                                          Args&&... args) {
  auto names = TestNames::Create(test_id, std::forward<Args>(args)...);
  const std::string full_name =
      absl::StrCat(names.suite, " ", names.test, " ", names.desc);
  if (!options.MatchesDoRegister(full_name)) {
    return std::nullopt;
  }
  names.should_skip = !options.ShouldRegister(full_name);
  test_id++;
  return names;
}

/// REGISTER GENERATED TESTS ///////////////////////////////////////////////////

// Utility to register a test logic a given number of times with a common
// random device. Generators may optionally define `Create(Rng&, size_t iter)`
// to place targeted edge cases in specific iterations within the existing
// `iters` budget without multiplying `RegisterCombinations`.
template <typename Fixture>
class RegisterFunctor {
 private:
  template <typename Logic, typename Rng, typename = void>
  struct HasIndexedCreate : std::false_type {};

  template <typename Logic, typename Rng>
  struct HasIndexedCreate<
      Logic, Rng,
      std::void_t<decltype(Logic::Create(std::declval<Rng&>(), size_t{}))>>
      : std::true_type {};

 public:
  template <typename Logic>
  void operator()() {
    DefaultDevice device(options_.GetSeedForParams(Logic::Name()));
    for (size_t i = 0; i < iters_; ++i) {
      if (options_.AtLimit(test_id_)) {
        return;
      }
      auto test_graph = [&]() {
        if constexpr (HasIndexedCreate<Logic, DefaultDevice>::value) {
          return Logic::Create(device, i);
        } else {
          return Logic::Create(device);
        }
      }();
      if (!test_graph) {
        LITERT_LOG(LITERT_WARNING, "Failed to create ATS test %lu, %s: %s",
                   test_id_, Logic::Name().data(),
                   test_graph.Error().Message().c_str());
        continue;
      }
      auto names = NamesForNextTest(
          test_id_, options_, Fixture::Name(), Logic::Name(),
          test_graph.Value()->Graph(), prefix_override_);
      if (!names) {
        continue;
      }
      Fixture::Register(std::move(*test_graph), options_, std::move(*names),
                        cap_.NewEntry());
    }
  }

  RegisterFunctor(size_t iters, size_t& test_id, const AtsConf& options,
                  typename Fixture::Capture& cap,
                  absl::string_view prefix_override)
      : iters_(iters),
        test_id_(test_id),
        options_(options),
        cap_(cap),
        prefix_override_(prefix_override) {}

 private:
  const size_t iters_;
  size_t& test_id_;
  const AtsConf& options_;
  typename Fixture::Capture& cap_;
  absl::string_view prefix_override_;
};

// Specializes the given test logic template with the cartesian product of
// the given type lists and registers each specialization a given number
// of times. Each of these registrations will yield a single test case with a
// different set of random parameters.
template <typename Fixture, template <typename...> typename Logic,
          typename... Lists>
void RegisterCombinations(size_t iters, size_t& test_id, const AtsConf& options,
                          typename Fixture::Capture& cap,
                          absl::string_view prefix_override = "") {
  RegisterFunctor<Fixture> f(iters, test_id, options, cap, prefix_override);
  ExpandProduct<Logic, Lists...>(f);
}

/// REGISTER EXTRA MODELS TESTS ////////////////////////////////////////////////

// Registers a test for each extra model passed in the options.
template <typename Fixture>
void RegisterExtraModels(size_t& test_id, const AtsConf& options,
                         typename Fixture::Capture& cap) {
  const auto extra_models = options.ExtraModels();
  LITERT_LOG(LITERT_INFO, "Registering %zu extra models", extra_models.size());
  for (const auto& file : extra_models) {
    if (options.AtLimit(test_id)) {
      return;
    }
    auto test_name = internal::Filename(file);
    if (!test_name || !internal::Exists(file) ||
        !EndsWith(*test_name, ".tflite")) {
      LITERT_LOG(LITERT_WARNING,
                 "Skipping invalid or non-tflite extra model %s",
                 file.c_str());
      continue;
    }
    auto names =
        NamesForNextTest(test_id, options, Fixture::Name(), ExtraModel::Name(),
                         *test_name, file, "user provided tflite");
    if (!names) {
      continue;
    }
    // Defer loading the .tflite model until SetUp() so all registered models
    // are not held in memory simultaneously.
    Fixture::Register(ExtraModel::CreateLazy(file), options, std::move(*names),
                      cap.NewEntry());
  }
}

}  // namespace litert::testing

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_ATS_REGISTER_H_
