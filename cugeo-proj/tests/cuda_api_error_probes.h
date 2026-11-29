// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Selection of the GPU harnesses' deliberate CUDA API-error probes.
//
// A probe provokes a CUDA API error on purpose and checks how cugeo-proj
// classifies it. CUGEO_PROJ_TEST_CUDA_API_ERROR_PROBES selects the probes:
// unset or "run" runs every probe, "skip" skips every probe. Any other value
// fails the harness with exit status 2. Each probe prints one stdout line,
// `CUDA API-error probe run: <name>` or `CUDA API-error probe skipped: <name>`,
// which tools/cugeo_proj_dev/qa/memcheck.py reads to pair the skipped probes of
// its reporting pass with the probes of its probe pass.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

inline bool cuda_api_error_probe(const char* name) {
  const char* mode = std::getenv("CUGEO_PROJ_TEST_CUDA_API_ERROR_PROBES");
  bool run = mode == nullptr || std::strcmp(mode, "run") == 0;
  if (!run && std::strcmp(mode, "skip") != 0) {
    std::fprintf(stderr, "CUGEO_PROJ_TEST_CUDA_API_ERROR_PROBES must be run or skip, not '%s'\n", mode);
    std::exit(2);
  }
  std::printf("CUDA API-error probe %s: %s\n", run ? "run" : "skipped", name);
  std::fflush(stdout);
  return run;
}
