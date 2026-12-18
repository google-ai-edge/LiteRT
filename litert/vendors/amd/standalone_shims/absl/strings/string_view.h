// The LiteRT vendor headers only use absl::string_view for C++ symbol-name constants.
#pragma once
#include <string_view>
namespace absl { using std::string_view; }
