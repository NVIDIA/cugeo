// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_H
#define CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_H

#include "cugeo/geometry/cudf/api.h"

#if defined(_WIN32)
#define CUGEO_GEOMETRY_CUDF_TEST_API __declspec(dllimport)
#elif defined(__GNUC__) || defined(__clang__)
#define CUGEO_GEOMETRY_CUDF_TEST_API __attribute__((visibility("default")))
#else
#define CUGEO_GEOMETRY_CUDF_TEST_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_get_build_identity(
    const uint8_t *expected_contract_digest,
    uint64_t expected_contract_digest_length,
    cugeo_geometry_cudf_build_identity_info *out_info,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only Phase 3D parity seam. This header is deliberately uninstalled. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_table_validate(
    const cugeo_geometry_cudf_table_desc *desc,
    cugeo_geometry_cudf_diagnostic *diagnostic);

CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_provider_spatial_table_validate(
    const cugeo_geometry_cudf_provider_spatial_table_desc *desc,
    cugeo_geometry_cudf_diagnostic *diagnostic);

CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_program_compile_report(
    const cugeo_geometry_cudf_program_desc *desc,
    const cugeo_geometry_cudf_digest256 *test_backend_digest,
    cugeo_geometry_cudf_program_info *out_info,
    cugeo_geometry_cudf_diagnostic *diagnostic);

#if defined(CUGEO_GEOMETRY_CUDF_NATIVE_TEST_SUPPORT)
enum {
  CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_CREATE = 1,
  CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_RECORD = 2,
  CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_STREAM_SYNCHRONIZE = 3,
  CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_DESTROY = 4,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_NONE = 0,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_SCHEMA_RELEASE = 1,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONTEXT_ENTRY = 2,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONSUMER_EVENT_RECORD = 3,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONSUMER_STREAM_SYNCHRONIZE = 4,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONSUMER_EVENT_DESTROY = 5,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_DEVICE_ROOT_RELEASE = 6,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_ALLOCATION_EVENT_RECORD = 7,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_ALLOCATION_STREAM_SYNCHRONIZE = 8,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_ALLOCATION_EVENT_DESTROY = 9,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_RESERVATION_RELEASE = 10,
  CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONTEXT_POP = 11,
  CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_CREATE = 1,
  CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_RECORD = 2,
  CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_CONTEXT_POP = 3,
  CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_CONTEXT_ENTRY = 4,
  CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_STREAM_SYNCHRONIZE = 5,
  CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_EVENT_DESTROY = 6,
  CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_CONTEXT_POP = 7,
  CUGEO_GEOMETRY_CUDF_TEST_MEMORY_CATEGORY_COUNT = 10,
  CUGEO_GEOMETRY_CUDF_TEST_CURRENT_RESOURCE_SENTINEL_BYTES = 4096
};

typedef struct cugeo_geometry_cudf_test_memory_counter {
  uint64_t live;
  uint64_t peak;
  uint64_t total;
} cugeo_geometry_cudf_test_memory_counter;

/* Build-tree-only flattened view of the native context coordinator. */
typedef struct cugeo_geometry_cudf_test_context_memory_snapshot {
  uint32_t struct_size;

  uint64_t admitted_device_bytes;
  uint64_t available_device_bytes;
  uint64_t live_queries;
  uint64_t admitted_queries;
  uint64_t live_input_reservations;
  uint64_t unique_external_input_allocations;
  uint64_t live_result_reservations;
  uint64_t published_result_reservations;
  uint64_t retired_result_reservations;
  uint64_t live_export_reservations;
  uint64_t peak_live_export_reservations;
  uint64_t admitted_export_reservations;
  uint64_t rejected_export_reservations;
  uint64_t live_export_resource_adaptors;
  uint64_t constructed_export_resource_adaptors;
  uint64_t destroyed_export_resource_adaptors;
  cugeo_geometry_cudf_test_memory_counter categories[CUGEO_GEOMETRY_CUDF_TEST_MEMORY_CATEGORY_COUNT];
  uint64_t reserved[4];
} cugeo_geometry_cudf_test_context_memory_snapshot;

typedef struct cugeo_geometry_cudf_test_current_resource_telemetry {
  uint32_t struct_size;

  uint64_t live_bytes;
  uint64_t peak_bytes;
  uint64_t total_bytes;
  uint64_t live_allocations;
  uint64_t peak_allocations;
  uint64_t total_allocations;
  uint64_t sentinel_bytes;
  uint64_t reserved[4];
} cugeo_geometry_cudf_test_current_resource_telemetry;

/* Build-tree-only result snapshot. Envelope fields are reservations; spatial
 * peak and relational upstream fields are attributed allocation telemetry.
 * Host-export and persistent-input accounting remain context snapshots. */
typedef struct cugeo_geometry_cudf_test_result_memory_snapshot {
  uint32_t struct_size;

  uint64_t result_id;
  uint64_t external_envelope_bytes;
  uint64_t spatial_envelope_bytes;
  uint64_t relational_envelope_bytes;
  uint64_t retained_spatial_device_bytes;
  uint64_t peak_spatial_device_bytes;
  uint64_t retained_relational_device_bytes;
  uint64_t unique_relational_allocations;
  uint64_t export_device_ceiling_bytes;
  uint64_t relational_charged_live_bytes;
  uint64_t relational_upstream_live_bytes;
  uint64_t relational_upstream_peak_bytes;
  uint64_t relational_upstream_total_bytes;
  uint64_t relational_upstream_live_allocations;
  uint64_t relational_upstream_peak_allocations;
  uint64_t relational_upstream_total_allocations;
  uint64_t reserved[2];
} cugeo_geometry_cudf_test_result_memory_snapshot;

typedef struct cugeo_geometry_cudf_test_current_resource_observer
    cugeo_geometry_cudf_test_current_resource_observer;

/* Build-tree-only one-shot driver-boundary failure injection. A failed call
 * leaves the lease valid for a serialized retry through the public API. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_lease_release_fail_once(
    cugeo_geometry_cudf_result_lease *lease,
    uint32_t failure_stage,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live host-export seam. The second device-to-host copy fails
 * to enqueue; the export still waits once, so the first copy completes before
 * it returns (CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH when it does not wait exactly once).
 * Earlier caller bytes are not rolled back; the failing and later
 * destinations remain untouched. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_second_copy(
    cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live host-export seam. Event creation fails before export
 * admission or any caller-buffer write. All state rolls back and the same
 * public result remains usable by a later ordinary host export. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_event_create_once(
    cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live host-export seam. Readiness event recording fails after
 * admission, allocation, and normalization enqueue but before any caller-buffer
 * copy. The uncertain post-enqueue closure and context must be quarantined. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_event_record_once(
    cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live host-export seam. Readiness event synchronization fails
 * after the event is recorded but before any caller-buffer copy. The uncertain
 * post-enqueue closure and context must be quarantined. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_event_synchronize_once(
    cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live host-export seam. Temporary device deallocation fails
 * after every caller-buffer copy is enqueued; the export waits for the copies,
 * so the copied output remains valid, while the still-live temporary and
 * context are quarantined. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_temporary_free_once(
    cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live host-export seam. The cleanup event record, the one
 * wait for the caller copies, fails after temporary deallocation has been
 * accepted. The still-charged reservation remains behind a quarantined
 * closure. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_cleanup_event_record_once(
    cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live host-export seam. Cleanup event synchronization, the
 * one wait for the caller copies, fails after both event records and one
 * accepted temporary deallocation. The still-charged reservation remains
 * quarantined. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_cleanup_event_synchronize_once(
    cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live host-export seam. Cleanup event destruction fails after
 * both records, both synchronizations, and temporary deallocation succeed. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_cleanup_event_destroy_once(
    cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live host-export seam. Reservation release fails after the
 * cleanup event is destroyed. The exact charged reservation is quarantined. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_reservation_release_once(
    cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live host-export seam. Final context pop fails after the
 * event, allocation, reservation, and resource adaptor have retired. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_context_pop_once(
    cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live host-export seam. Device allocation fails after the
 * export reservation is admitted but before normalization or any caller-buffer
 * write. Admission, event, result-retain, and context state must roll back. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_allocate_once(
    cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live Arrow Device seam. Export succeeds through the public
 * production state machine, then one selected void-callback retirement stage
 * fails. The seam releases the schema root, then the array root, while the
 * one-shot injection is active. It returns CUGEO_GEOMETRY_CUDF_SUCCESS once the selected
 * stage failed and every retirement call the stage implies ran: a failed
 * schema release leaves the array's retirement to run in full; every later
 * stage quarantines the context. Otherwise it returns CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
 * as for CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_NONE, which injects nothing and so
 * never observes a failure. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status
cugeo_geometry_cudf_test_result_export_arrow_device_fail_retirement_once(
    cugeo_geometry_cudf_result *result,
    const cugeo_geometry_cudf_cuda_consumer *consumer,
    uint32_t failure_stage,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live execution seam for stage programs. The execution's
 * `fail_call`-th cuda-provider call (1-based) fails with CUGEO_GEOMETRY_CUDA_CAPACITY, a
 * terminal failure after whatever progress the earlier calls made; UINT64_MAX
 * only counts. Writes the calls the execution reached, releases a successful
 * execution's result, and returns the execution's status. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_execute_fail_stage_spatial_call(
    cugeo_geometry_cudf_context *context,
    cugeo_geometry_cudf_program *program,
    const cugeo_geometry_cudf_execute_desc *desc,
    uint64_t fail_call,
    uint64_t *calls_reached,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Build-tree-only live execution seam. A selected result construction,
 * publication, or retirement boundary fails once while the production execute
 * path uses the otherwise-real NativeResultOps table. Construction failures
 * return no result; retirement failures release the locally produced result
 * before this call returns. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_execute_fail_result_state_once(
    cugeo_geometry_cudf_context *context,
    cugeo_geometry_cudf_program *program,
    const cugeo_geometry_cudf_execute_desc *desc,
    uint32_t failure_stage,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Imports the live Arrow C Device roots through libcudf's public consumer API
 * and copies that imported view into caller-owned host spans. The roots remain
 * caller-owned and must be released after this call. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_cudf_consume_arrow_device(
    const struct ArrowSchema *schema,
    const struct ArrowDeviceArray *array,
    uint64_t consumer_stream,
    cugeo_geometry_cudf_mutable_host_table_desc *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Reports actual live coordinator counters without enlarging the installed ABI. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_context_memory_telemetry(
    const cugeo_geometry_cudf_context *context,
    cugeo_geometry_cudf_test_context_memory_snapshot *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Reports the exact reservation-owned execution/result snapshot without
 * enlarging the installed ABI. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_memory_telemetry(
    const cugeo_geometry_cudf_result *result,
    cugeo_geometry_cudf_test_result_memory_snapshot *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Capturing may initialize libcudf's default pool. Verification requires the
 * same resource reference after native work. Context creation wraps the
 * process resource in the backend's pageable fallback once, so capture after
 * the first context creation. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_pinned_resource_capture(
    cugeo_geometry_cudf_diagnostic *diagnostic);

CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_pinned_resource_verify(
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Test-process fault injection only. The first call with refuse != 0
 * replaces libcudf's process pinned-host resource, for the process, with one
 * that refuses every allocation exactly as a failed cudaHostAlloc does
 * (rmm::bad_alloc, cudaErrorInvalidValue) while refusing, and otherwise
 * passes allocations to the resource it replaced; it forwards releases of
 * blocks it did not allocate to that resource. Each call sets whether it
 * refuses. No pinned memory is requested while refusing. The next context
 * creation wraps it in the backend's pageable fallback. Refusals reports the
 * process-wide count. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_pinned_host_refuse(
    uint32_t refuse, cugeo_geometry_cudf_diagnostic *diagnostic);

CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_pinned_host_refusals(
    uint64_t *refusals, cugeo_geometry_cudf_diagnostic *diagnostic);

/* Test-process fault injection only. The first call with refuse != 0
 * replaces libcudf's process pinned-host resource, for the process, with a
 * pageable fallback (the backend's adaptor, built into this module) directly
 * over the refusing resource of cugeo_geometry_cudf_test_pinned_host_refuse, which must
 * have been installed (else CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT). Its pageable blocks come
 * from a source that refuses every request as host memory exhaustion does
 * (std::bad_alloc) while refusing, and otherwise serves them from
 * new/delete. Each call sets whether it refuses. While both refuse, every
 * staging allocation fails with CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED; the next context
 * creation wraps this fallback in the backend's own, which passes that
 * failure through. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_pinned_host_pageable_refuse(
    uint32_t refuse, cugeo_geometry_cudf_diagnostic *diagnostic);

/* Test-process setup only. Installs a statistics-tracked current RMM resource
 * (an application's resource), holds a filled 4 KiB sentinel on the supplied
 * exact-context stream, and restores the previous resource on release.
 * Telemetry and release fail unless the resource is still current. The
 * backend never displaces it; libcudf temporaries the backend's calls make
 * pass through it (total counters), and release fails unless every one was
 * freed and the sentinel is intact. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_current_resource_observer_create(
    uint64_t consumer_stream,
    cugeo_geometry_cudf_test_current_resource_observer **output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

/* Test-process setup only. Sets a process-wide flag that fails the next
 * explicit consumer-context retirement (ConsumerContextScope::finish()) in any
 * test export that uses the scope: the cugeo_geometry_cudf_test_current_resource_observer_*
 * calls and cugeo_geometry_cudf_test_cudf_consume_arrow_device. The real pop still runs, then
 * the call fails with CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, as for a failed pop. The flag
 * clears when it fires; a pop during exception unwinding neither fires nor
 * clears it. */
CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_consumer_context_fail_pop_once(
    cugeo_geometry_cudf_diagnostic *diagnostic);

CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_current_resource_observer_telemetry(
    const cugeo_geometry_cudf_test_current_resource_observer *observer,
    cugeo_geometry_cudf_test_current_resource_telemetry *output,
    cugeo_geometry_cudf_diagnostic *diagnostic);

CUGEO_GEOMETRY_CUDF_TEST_API cugeo_geometry_cudf_status cugeo_geometry_cudf_test_current_resource_observer_release(
    cugeo_geometry_cudf_test_current_resource_observer *observer,
    cugeo_geometry_cudf_test_current_resource_telemetry *final_output,
    cugeo_geometry_cudf_diagnostic *diagnostic);
#endif

#ifdef __cplusplus
}
#endif

#endif
