// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the assertion and case runner of the cudf-interop tests.
// Does not own: any fixture or expected result.
#pragma once
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

namespace interop_test {
inline void require(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error("FAILED: " + what);
}
// Runs each named case; prints one PASS or FAIL line per case.
template <class Cases>
int run_cases(const Cases& cases) {
  int failures = 0;
  for (const auto& [name, body] : cases) {
    try {
      body();
      std::cout << "PASS " << name << '\n';
    } catch (const std::exception& error) {
      ++failures;
      std::cout << "FAIL " << name << ": " << error.what() << '\n';
    }
  }
  return failures ? 1 : 0;
}
} // namespace interop_test
