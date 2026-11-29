// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-test of cugeo::geometry::cuda::test_support::driver_symbol in a process that does
// not link the CUDA driver: the lookup falls back to opening libcuda.so.1,
// returns the driver's definition, and aborts naming a missing entry point.
// Needs an installed CUDA driver, no device.
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
namespace support = cugeo::geometry::cuda::test_support;

void expect(bool value, const char* what) {
    if (value) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}

bool driver_loaded() { return ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD) != nullptr; }

void opens_the_driver() {
    expect(!driver_loaded(), "the driver is not loaded before the lookup, so the fallback runs");
    const auto version = support::driver_symbol<int (*)(int*)>("cuDriverGetVersion");
    int value = 0;
    expect(version(&value) == 0 && value > 0, "driver_symbol returns the driver's cuDriverGetVersion");
    expect(driver_loaded(), "the fallback loaded libcuda.so.1");
    const auto length = support::driver_symbol<std::size_t (*)(const char*)>("strlen");
    expect(length("seam") == 4, "driver_symbol returns a definition next in lookup order first");
}

void missing_entry_aborts() {
    int pipe_ends[2];
    expect(::pipe(pipe_ends) == 0, "pipe");
    const pid_t child = ::fork();
    expect(child >= 0, "fork");
    if (child == 0) {
        ::dup2(pipe_ends[1], STDERR_FILENO);
        ::close(pipe_ends[0]);
        support::driver_symbol<void (*)()>("cuCugeoNoSuchEntry");
        std::_Exit(0);
    }
    ::close(pipe_ends[1]);
    std::string output;
    char buffer[256];
    for (ssize_t read; (read = ::read(pipe_ends[0], buffer, sizeof(buffer))) > 0;) output.append(buffer, read);
    ::close(pipe_ends[0]);
    int status = 0;
    expect(::waitpid(child, &status, 0) == child, "waitpid");
    expect(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, "a missing driver entry aborts the process");
    expect(output.find("cuCugeoNoSuchEntry") != std::string::npos, "driver_symbol names the missing entry");
}

}  // namespace

int main() {
    opens_the_driver();
    missing_entry_aborts();
    std::puts("driver lookups: passed");
    return 0;
}
