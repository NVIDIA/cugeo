// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace cugeo::geometry::cudf::test {

// Prints `what` and exits 1 when `condition` is false.
inline void expect(bool condition, char const* what)
{
  if (condition) return;
  std::fprintf(stderr, "FAIL: %s\n", what);
  std::exit(1);
}

// The wait status of a forked child that ran `body` and then exited 0.
template <class Body>
int run_in_child(Body body)
{
  std::fflush(nullptr);
  pid_t const child = ::fork();
  expect(child >= 0, "fork");
  if (child == 0) {
    body();
    std::fflush(nullptr);
    std::_Exit(0);
  }
  int status = 0;
  expect(::waitpid(child, &status, 0) == child, "waitpid");
  return status;
}

// Runs `body` in a child that must die of SIGABRT.
template <class Body>
void aborts(Body body, char const* what)
{
  int const status = run_in_child(body);
  expect(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, what);
}

// Runs `body` in a child that must exit 0.
template <class Body>
void passes_in_child(Body body, char const* what)
{
  int const status = run_in_child(body);
  expect(WIFEXITED(status) && WEXITSTATUS(status) == 0, what);
}

// The environment variable that names the check a re-run performs.
inline constexpr char kRerunCheck[] = "CUGEO_GEOMETRY_CUDF_SELF_TEST_CHECK";

// True when this process is a re-run for `check`.
inline bool rerun_for(std::string_view check)
{
  char const* const value = std::getenv(kRerunCheck);
  return value != nullptr && check == value;
}

// Runs this executable again, without arguments and with kRerunCheck set to
// `check`, in a child that must die of SIGABRT.
inline void aborts_when_rerun(char const* check, char const* what)
{
  aborts(
      [check] {
        ::setenv(kRerunCheck, check, 1);
        char* const argv[] = {const_cast<char*>("/proc/self/exe"), nullptr};
        ::execv(argv[0], argv);
        std::_Exit(127);
      },
      what);
}

// Each fails the process, through `expect`, when its helper stops holding,
// refusing or counting as its callers rely on.
void expect_status_self_test();  // expect_status_test.cpp
void fake_driver_self_test();  // fake_driver_test.cpp
// Forks the checks that use CUDA, so it runs before its caller calls CUDA.
void host_io_self_test();  // host_io_test.cpp
// Creates contexts in this process; in a re-run for its refusal check it
// performs that check and nothing after it.
void native_test_context_self_test();  // native_test_context_test.cpp

}
