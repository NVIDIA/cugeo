// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-test of cugeo_geometry_cuda_test_support's seam lookups: next_symbol and
// seam_symbol return the definition they name, a missing symbol aborts with
// its name on stderr instead of returning null, and called_from_sdk tells an
// address in the SDK image from one in this executable, and copy_recorder.hpp
// counts a copy only from an SDK caller, records its destination while a
// recording lives, and defines the three entry points in this executable.
#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"

#include "cugeo/geometry/cuda/api.h"

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
namespace support = cugeo::geometry::cuda::test_support;

void expect(bool value, const char* what) {
    if (value) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}

void finds_defined_symbols() {
    const auto length = support::next_symbol<std::size_t (*)(const char*)>("strlen");
    expect(length("seam") == 4, "next_symbol returns the next strlen");
    // A direct call keeps the SDK a link dependency under --as-needed.
    cugeo_geometry_cuda_context_release(nullptr);
    const auto release = support::seam_symbol<void (*)(cugeo_geometry_cuda_context*)>("cugeo_geometry_cuda_context_release");
    expect(release != nullptr, "seam_symbol returns a loaded definition");
}

// Runs `lookup` in a child and returns its stderr; the child must die of
// SIGABRT.
template <class Lookup>
std::string aborted_with(Lookup lookup) {
    int pipe_ends[2];
    expect(::pipe(pipe_ends) == 0, "pipe");
    const pid_t child = ::fork();
    expect(child >= 0, "fork");
    if (child == 0) {
        ::dup2(pipe_ends[1], STDERR_FILENO);
        ::close(pipe_ends[0]);
        lookup();
        std::_Exit(0);
    }
    ::close(pipe_ends[1]);
    std::string output;
    char buffer[256];
    for (ssize_t read; (read = ::read(pipe_ends[0], buffer, sizeof(buffer))) > 0;) output.append(buffer, read);
    ::close(pipe_ends[0]);
    int status = 0;
    expect(::waitpid(child, &status, 0) == child, "waitpid");
    expect(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, "a missing symbol aborts the process");
    return output;
}

void missing_symbols_abort() {
    const auto next = aborted_with([] { support::next_symbol<void (*)()>("cugeo_no_such_entry"); });
    expect(next.find("cugeo_no_such_entry") != std::string::npos, "next_symbol names the missing entry");
    const auto seam = aborted_with([] { support::seam_symbol<void (*)()>("cugeo_no_such_seam", "preload it"); });
    expect(seam.find("cugeo_no_such_seam") != std::string::npos && seam.find("preload it") != std::string::npos,
           "seam_symbol names the missing control and how to load it");
}

void attributes_callers() {
    const void* sdk = ::dlsym(RTLD_DEFAULT, "cugeo_geometry_cuda_context_release");
    expect(sdk != nullptr, "the SDK is linked");
    expect(support::called_from_sdk(sdk), "an SDK address is the SDK's");
    expect(!support::called_from_sdk(reinterpret_cast<const void*>(&attributes_callers)),
           "an address in this executable is not the SDK's");
}

void records_sdk_copies() {
    const auto before = support::device_to_host_copies();
    char first = 0, second = 0, own = 0;
    std::vector<const void*> recorded;
    {
        const support::DeviceToHostDestinations destinations;
        support::detail::note_copy(::dlsym(RTLD_DEFAULT, "cugeo_geometry_cuda_context_release"), &first, 8);
        support::detail::note_copy(::dlsym(RTLD_DEFAULT, "cugeo_geometry_cuda_context_release"), &second, 4);
        support::detail::note_copy(reinterpret_cast<const void*>(&records_sdk_copies), &own, 16);
        recorded = destinations.addresses();
    }
    support::detail::note_copy(::dlsym(RTLD_DEFAULT, "cugeo_geometry_cuda_context_release"), &own, 2);
    const auto copied = support::device_to_host_copies() - before;
    expect(copied.bytes == 14 && copied.copies == 3, "only copies from the SDK are counted, by size and call");
    expect(recorded == std::vector<const void*>{&first, &second},
           "a recording holds the destinations of the SDK's copies during its life, in order");
    expect(::dlsym(RTLD_DEFAULT, "cudaMemcpyAsync") == reinterpret_cast<void*>(&cudaMemcpyAsync) &&
               ::dlsym(RTLD_DEFAULT, "cudaMemcpy2DAsync") == reinterpret_cast<void*>(&cudaMemcpy2DAsync) &&
               ::dlsym(RTLD_DEFAULT, "cuMemcpyDtoHAsync_v2") == reinterpret_cast<void*>(&cuMemcpyDtoHAsync_v2),
           "the executable's recorder entry points come first in lookup order");
}

}  // namespace

int main() {
    finds_defined_symbols();
    missing_symbols_abort();
    attributes_callers();
    records_sdk_copies();
    support::sdk_image_anchor = reinterpret_cast<const void*>(&attributes_callers);
    expect(support::called_from_sdk(reinterpret_cast<const void*>(&records_sdk_copies)), "executable anchor admits its image");
    expect(!support::called_from_sdk(::dlsym(RTLD_DEFAULT, "cugeo_geometry_cuda_context_release")), "anchor excludes another image");
    const auto before = support::device_to_host_copies();
    support::detail::note_copy(reinterpret_cast<const void*>(&records_sdk_copies), nullptr, 16);
    const auto copied = support::device_to_host_copies() - before;
    expect(copied.copies == 1 && copied.bytes == 16, "anchored executable copy is measured");
    support::sdk_image_anchor = nullptr;
    std::puts("interposer lookups: passed");
    return 0;
}
