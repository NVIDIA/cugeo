// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_LOCAL_PHYSICAL_H
#define CUGEO_LOCAL_PHYSICAL_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct CugeoPhysicalModel CugeoPhysicalModel;
typedef struct CugeoPhysicalBytes CugeoPhysicalBytes;
typedef struct CugeoPhysicalResources CugeoPhysicalResources;
typedef struct { size_t size; int32_t kind; uint8_t message[768]; } CugeoPhysicalError;
typedef struct { const uint8_t *data; size_t length; } CugeoPhysicalView;
/* Local experimental ABI. Status: 0 success, 1 invalid input, 2 unsupported
 * meaning/capability, 3 resources, 4 CUDA, 5 internal failure. Errors require
 * size == sizeof(CugeoPhysicalError). JSON carries configuration/descriptors
 * only, never science arrays. All handles are serial and caller-confined.
 * Open/plan perform no CUDA work. Output handles/views are cleared on failure. */
int32_t cugeo_local_physical_open(const uint8_t *,size_t,CugeoPhysicalModel **,CugeoPhysicalError *);
/* Shared immutable host preparation; limits count retained entries. Models keep
 * independent leases after resources_close consumes and clears the handle.
 * Configure device terrain before opening models; context/library stay live
 * through all leases. Capacity charges live tiles, including evicted leases. */
int32_t cugeo_local_physical_resources_create(size_t,size_t,size_t,size_t,CugeoPhysicalResources **,CugeoPhysicalError *);
int32_t cugeo_local_physical_resources_close(CugeoPhysicalResources **,CugeoPhysicalError *);
int32_t cugeo_local_physical_open_shared(const CugeoPhysicalResources *,const uint8_t *,size_t,CugeoPhysicalModel **,CugeoPhysicalError *);
int32_t cugeo_local_physical_resources_terrain(const CugeoPhysicalResources *,uintptr_t,size_t,const char *,CugeoPhysicalError *);
int32_t cugeo_local_physical_resources_terrain_clear(const CugeoPhysicalResources *,CugeoPhysicalError *);
int32_t cugeo_local_physical_resources_terrain_evict_unused(const CugeoPhysicalResources *,CugeoPhysicalError *);
/* Write nine size_t totals/counters in PhysicalResources.terrain_info order. */
int32_t cugeo_local_physical_resources_terrain_info(const CugeoPhysicalResources *,size_t *,CugeoPhysicalError *);
int32_t cugeo_local_physical_preload_terrain(CugeoPhysicalModel *,uintptr_t,uintptr_t,CugeoPhysicalError *);
int32_t cugeo_local_physical_plan(CugeoPhysicalModel *,const uint8_t *,size_t,CugeoPhysicalError *);
typedef struct {
  const double *rows; size_t row_count;
  const double *raw; size_t raw_count;
  const double *pixels; size_t column_count;
  const double *sensor_lines;
  const double *label_columns; size_t label_column_count;
  const double *label_lines; size_t label_line_count;
  double west, south, east, north, tangent_margin;
} CugeoPhysicalHostView;
/* Diagnostic immutable host arrays: rows[row_count,12], raw[raw_count,3],
 * pixels[column_count], sensor_lines[row_count], and complete lattice labels.
 * Borrowed until replan or close; never GPU execution input from the caller. */
int32_t cugeo_local_physical_host_view(CugeoPhysicalModel *,const char *,const char *,CugeoPhysicalHostView *,CugeoPhysicalError *);
int32_t cugeo_local_physical_describe(CugeoPhysicalModel *,CugeoPhysicalBytes **,CugeoPhysicalView *,CugeoPhysicalError *);
/* Consumes and clears *owner; accepts a cleared slot. */
int32_t cugeo_local_physical_bytes_release(CugeoPhysicalBytes **owner,CugeoPhysicalError *);
/* Contiguous Float64 output [3,rows,columns] is degrees/degrees/metres WGS84
 * ellipsoidal height; unresolved points are NaN. unresolved is an aligned u64
 * scalar. Caller retains both allocations until execution completion. All
 * calls bind the model to this exact current context/nondefault stream.
 * index is cleared to SIZE_MAX on failure. Launch is asynchronous; no default
 * stream or device-wide wait is introduced. Partial failure drains owned work
 * before releasing scratch. */
int32_t cugeo_local_physical_compute(CugeoPhysicalModel *,const char *,const char *,uintptr_t context,uintptr_t stream,uint64_t output,size_t output_bytes,uint64_t unresolved,size_t *index,CugeoPhysicalError *);
/* Copy geocentric geometric Sun positions in ITRS metres to caller-owned,
 * aligned Float64 host storage [N,3], in requested order. Null lines with
 * line_count=0 selects all planned sensor rows; otherwise lines is a nonempty,
 * aligned array of one-based sensor lines and N=line_count. Output count is
 * exactly 3*N. Lines must be finite with dates in the ephemeris/attitude span
 * plus 10 seconds. Invalid lines, pointers or counts return status 1.
 * CPU only; no CUDA work, retained output pointer or pixel downloads. */
int32_t cugeo_local_physical_sun_vectors(CugeoPhysicalModel *,const char *,const char *,const double *,size_t,double *,size_t,CugeoPhysicalError *);
/* Copy one geocentric geometric ITRS Sun state to caller-owned, aligned
 * Float64 host storage [2,3]: position in metres, then velocity in metres/sec.
 * Count is exactly 6; the one-based sensor line has the validation above.
 * Position uses ERFA epv00 (TT for TDB), c2t06a and embedded IERS data.
 * Velocity includes orbital motion and nominal spin about ITRS z. It omits
 * the polar-motion tilt of the spin axis and slow frame rates, including
 * polar-motion and precession/nutation rates, over a granule's few seconds.
 * Invalid line, pointer or count returns status 1. CPU only; no pointer retained. */
int32_t cugeo_local_physical_sun_state(CugeoPhysicalModel *,const char *,const char *,double,double *,size_t,CugeoPhysicalError *);
/* SIZE_MAX waits all executions. Wait/close drain only model-owned work.
 * Query sets ready=0 for pending work, propagating asynchronous errors. */
int32_t cugeo_local_physical_wait(CugeoPhysicalModel *,size_t,CugeoPhysicalError *);
int32_t cugeo_local_physical_query(CugeoPhysicalModel *,size_t,uint32_t *ready,CugeoPhysicalError *);
/* Drains owned work, then consumes and clears *owner before destruction.
 * A drain failure leaves the slot live for retry; a caught destructor failure
 * leaves it cleared. Keep the bound CUDA context current through close. */
int32_t cugeo_local_physical_close(CugeoPhysicalModel **owner,CugeoPhysicalError *);
#ifdef __cplusplus
}
#endif
#endif
