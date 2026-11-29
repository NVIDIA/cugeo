// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Licensed under the Apache License, Version 2.0.
//
// Private qualification instrumentation. This header contributes no state,
// instructions, or exported symbols unless CUGEO_PROJ_QUALIFICATION_TELEMETRY is
// defined by the explicit qualification-telemetry Cargo feature.
#pragma once

#ifdef CUGEO_PROJ_QUALIFICATION_TELEMETRY

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

constexpr uint32_t kCugeoProjQualificationIterationBins = 32;
constexpr uint32_t kCugeoProjQualificationForceGuardedPath = 0xfffffffeu;

struct CugeoProjQualificationSolverRecord {
  unsigned long long invocations;
  unsigned long long successes;
  unsigned long long failures;
  unsigned long long fallbacks;
  unsigned long long forced_exhaustions;
  unsigned long long iterations[kCugeoProjQualificationIterationBins];
};

// Static device state intentionally gives each CUDA translation unit an
// independent binding. This avoids relocatable device code and lets the
// qualification runner select exactly the source artifact being measured.
static __device__ CugeoProjQualificationSolverRecord*
    cugeo_proj_qualification_records = nullptr;
static __device__ uint32_t cugeo_proj_qualification_record_count = 0;
static __device__ uint32_t cugeo_proj_qualification_forced_iteration_cap =
    0xffffffffu;

__device__ __forceinline__ bool cugeo_proj_qualification_iteration_allowed(
    uint32_t iteration) {
  return iteration < cugeo_proj_qualification_forced_iteration_cap;
}

__device__ __forceinline__ bool cugeo_proj_qualification_force_guarded_path() {
  return cugeo_proj_qualification_forced_iteration_cap ==
         kCugeoProjQualificationForceGuardedPath;
}

__device__ __forceinline__ void cugeo_proj_qualification_record_solver(
    uint32_t solver, uint32_t iterations, bool success, bool fallback = false,
    bool forced_exhaustion = false) {
  if (cugeo_proj_qualification_records == nullptr ||
      solver >= cugeo_proj_qualification_record_count) {
    return;
  }
  CugeoProjQualificationSolverRecord* record =
      cugeo_proj_qualification_records + solver;
  atomicAdd(&record->invocations, 1ULL);
  atomicAdd(success ? &record->successes : &record->failures, 1ULL);
  if (fallback) atomicAdd(&record->fallbacks, 1ULL);
  if (forced_exhaustion) atomicAdd(&record->forced_exhaustions, 1ULL);
  const uint32_t bin =
      iterations < kCugeoProjQualificationIterationBins
          ? iterations
          : kCugeoProjQualificationIterationBins - 1;
  atomicAdd(&record->iterations[bin], 1ULL);
}

static cudaError_t cugeo_proj_qualification_configure_translation_unit(
    CugeoProjQualificationSolverRecord* records, uint32_t record_count,
    uint32_t forced_iteration_cap, cudaStream_t stream) {
  cudaError_t status = cudaMemcpyToSymbolAsync(
      cugeo_proj_qualification_records, &records, sizeof(records), 0,
      cudaMemcpyHostToDevice, stream);
  if (status != cudaSuccess) return status;
  status = cudaMemcpyToSymbolAsync(cugeo_proj_qualification_record_count,
                                   &record_count, sizeof(record_count), 0,
                                   cudaMemcpyHostToDevice, stream);
  if (status != cudaSuccess) return status;
  return cudaMemcpyToSymbolAsync(
      cugeo_proj_qualification_forced_iteration_cap, &forced_iteration_cap,
      sizeof(forced_iteration_cap), 0, cudaMemcpyHostToDevice, stream);
}

#define CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE() uint32_t cugeo_proj_qt_iterations = 0
#define CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(solver, iteration)              \
  do {                                                                         \
    if (!cugeo_proj_qualification_iteration_allowed(iteration)) {                 \
      cugeo_proj_qualification_record_solver(solver, cugeo_proj_qt_iterations, false,\
                                           false, true);                        \
      return false;                                                            \
    }                                                                          \
    cugeo_proj_qt_iterations = (iteration) + 1;                                   \
  } while (0)
#define CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(solver, success, fallback)          \
  do {                                                                         \
    const bool cugeo_proj_qt_success = (success);                                 \
    cugeo_proj_qualification_record_solver(solver, cugeo_proj_qt_iterations,         \
                                         cugeo_proj_qt_success, fallback, false);  \
    return cugeo_proj_qt_success;                                                 \
  } while (0)

#else

#define CUGEO_PROJ_QUALIFICATION_SOLVER_SCOPE()
#define CUGEO_PROJ_QUALIFICATION_SOLVER_ITERATION(solver, iteration) do { } while (0)
#define CUGEO_PROJ_QUALIFICATION_SOLVER_RETURN(solver, success, fallback) return (success)

#endif
