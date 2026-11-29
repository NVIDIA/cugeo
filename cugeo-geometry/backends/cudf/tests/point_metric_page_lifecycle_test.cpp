// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns host allocation reuse and page/lease/cursor retirement order of the
// production PointMetric page scanner over its private operation boundary.
// Does not own SDK device computation or the rows metric_rows builds from the
// pages.
#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include "point_metric_pages.hpp"
#include "api_boundary.hpp"
#include <cugeo_geometry_cudf_interop_test_support/host_allocation.hpp>
#include <cugeo_geometry_cudf_interop_test_support/lifecycle_fakes.hpp>
#include <array>
#include <cassert>
#include <cstdio>
#include <string_view>

using namespace cugeo::geometry::cudf::detail;
namespace allocation = cugeo_geometry_cudf_interop_test_support::host_allocation;
namespace {
using cugeo_geometry_cudf_interop_test_support::lifecycle::FakeCursor;
using cugeo_geometry_cudf_interop_test_support::lifecycle::FakeHandle;
using cugeo_geometry_cudf_interop_test_support::lifecycle::FakeLease;
enum class Fault { none, borrow, borrow_and_release, view, sink, release, sink_and_release, cancel };
struct Scan {
  FakeCursor cursor;
  FakeHandle page;
  FakeLease lease;
  std::uint64_t row{};
  double distance{1};
  unsigned pages{3}, advanced{}, borrowed{}, released{}, retired{}, cancelled{}, sinks{};
  unsigned capacity_refusals{};
  bool empty{}, page_live{}, lease_live{}, quarantined{}, refuse_after_first{};
  Fault fault{};
  unsigned failure_page{1};
  cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease> retained;
};
Scan& scan(void* state) { return *static_cast<Scan*>(state); }
template<class T, class U> T* token(U& value) { return reinterpret_cast<T*>(&value); }
cugeo_geometry_cuda_status memory(void*, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_memory_info* out, cugeo_geometry_cuda_diagnostic*) noexcept {
  out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; out->device_ordinal=0; return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status create(void* state, cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_geometry*,
    cugeo_geometry_cuda_point_metric_filter_request const*, cugeo_geometry_cuda_point_metric_cursor** out,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*) noexcept {
  *out=token<cugeo_geometry_cuda_point_metric_cursor>(scan(state).cursor); return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
void release_cursor(void* state, cugeo_geometry_cuda_point_metric_cursor*) noexcept {
  auto& s=scan(state); assert(!s.page_live); ++s.retired;
}
cugeo_geometry_cuda_status cancel(void* state, cugeo_geometry_cuda_point_metric_cursor*, cugeo_geometry_cuda_diagnostic*) noexcept {
  auto& s=scan(state); assert(!s.page_live); ++s.cancelled; return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status next(void* state, cugeo_geometry_cuda_point_metric_cursor*, std::uint64_t,
    cugeo_geometry_cuda_result** out, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*) noexcept {
  auto& s=scan(state); assert(!s.page_live && !s.lease_live);
  if (s.capacity_refusals) { --s.capacity_refusals; *out=nullptr; return CUGEO_GEOMETRY_CUDA_CAPACITY; }
  ++s.advanced; s.page_live=true; *out=token<cugeo_geometry_cuda_result>(s.page); return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status info(void* state, cugeo_geometry_cuda_point_metric_cursor*, cugeo_geometry_cuda_point_metric_cursor_info* out,
    cugeo_geometry_cuda_diagnostic*) noexcept {
  auto& s=scan(state); out->state=s.advanced==s.pages ? CUGEO_GEOMETRY_CUDA_CURSOR_DONE : CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
  out->scanned_rows=s.advanced; out->emitted_rows=s.empty ? 0 : s.advanced;
  out->batches=s.advanced; out->submitted_launches=s.advanced; return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
void release_page(void* state, cugeo_geometry_cuda_result*) noexcept {
  auto& s=scan(state); assert(s.page_live);
  assert(!s.lease_live || s.quarantined); s.page_live=false; ++s.released;
}
cugeo_geometry_cuda_status result_info(void* state, cugeo_geometry_cuda_result*, cugeo_geometry_cuda_result_info* out, cugeo_geometry_cuda_diagnostic*) noexcept {
  auto& s=scan(state); out->kind=CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS; out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  out->length=s.empty ? 0 : 1; out->capacity=1; return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status borrow(void* state, cugeo_geometry_cuda_result*, CUstream, cugeo_geometry_cuda_cuda_point_metric_result_view* out,
    cugeo_geometry_cuda_device_lease** lease, cugeo_geometry_cuda_diagnostic*) noexcept {
  auto& s=scan(state); assert(s.page_live && !s.lease_live); ++s.borrowed; s.lease_live=true;
  *lease=token<cugeo_geometry_cuda_device_lease>(s.lease);
  out->kind=CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS; out->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  out->length=out->capacity=1; out->source_rows=&s.row; out->distances=&s.distance;
  out->cuda_context=token<CUctx_st>(s.cursor); out->device_ordinal=0;
  if (s.advanced==s.failure_page && s.fault==Fault::view) out->source_rows=nullptr;
  return s.advanced==s.failure_page &&
      (s.fault==Fault::borrow || s.fault==Fault::borrow_and_release)
      ? CUGEO_GEOMETRY_CUDA_STALE_RESOURCE : CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status release_lease(void* state, cugeo_geometry_cuda_device_lease* lease, cugeo_geometry_cuda_diagnostic*) noexcept {
  auto& s=scan(state); assert(lease==token<cugeo_geometry_cuda_device_lease>(s.lease));
  assert((s.page_live || s.quarantined) && s.lease_live); ++s.retired;
  if (s.advanced==s.failure_page && (s.fault==Fault::release ||
      s.fault==Fault::sink_and_release || s.fault==Fault::borrow_and_release)) return CUGEO_GEOMETRY_CUDA_CAPACITY;
  s.lease_live=false; return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
void quarantine(void* state, cugeo::geometry::cudf_interop::lease_ticket<cugeo_geometry_cuda_device_lease> ticket) noexcept {
  auto& s=scan(state); assert(s.page_live && s.lease_live && !s.retained);
  assert(ticket->value==token<cugeo_geometry_cuda_device_lease>(s.lease));
  s.quarantined=true; s.retained=std::move(ticket);
}
void sink(void* state, PointMetricPage const& page) {
  auto& s=scan(state); assert(s.page_live && s.lease_live && page.length==1);
  assert(page.source_rows==&s.row && page.distances==&s.distance); ++s.sinks;
  if (s.refuse_after_first) allocation::fail_allocations=true;
  if (s.advanced==s.failure_page && (s.fault==Fault::sink || s.fault==Fault::sink_and_release))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"sink failure");
}
void before(void* state, char const* subject) {
  auto& s=scan(state);
  if (s.fault==Fault::cancel && s.advanced==s.failure_page && std::string_view{subject}=="advance point metric cursor")
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"cancel scan");
}
PointMetricPageScanTelemetry run(Scan& s) {
  PointMetricSpatialOps ops{memory,create,release_cursor,next,cancel,info,
      release_page,result_info,borrow,release_lease,&s};
  PointMetricPageScanRequest request{token<cugeo_geometry_cuda_context>(s.cursor),token<cugeo_geometry_cuda_geometry>(s.page),
      token<cugeo_geometry_cuda_geometry>(s.page),0,s.pages,4,0,true,token<CUctx_st>(s.cursor),0};
  return scan_point_metric_pages(request,::cuda::stream_ref{cudaStream_t{nullptr}}, {quarantine,&s},sink,&s,before,&s,ops);
}
void failure_order() {
  for (unsigned failure_page : {1U, 2U}) {
    for (auto fault : {Fault::borrow, Fault::borrow_and_release, Fault::view,
                       Fault::sink, Fault::release, Fault::sink_and_release, Fault::cancel}) {
      Scan s;
      s.fault = fault;
      s.failure_page = failure_page;
      auto const expected = fault == Fault::view ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
          : fault == Fault::release ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED
          : (fault == Fault::borrow || fault == Fault::borrow_and_release)
              ? CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH : CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
      bool raised = false;
      try { (void)run(s); }
      catch (StatusError const& error) { raised = error.status() == expected; }
      allocation::fail_allocations = false;
      assert(raised && s.released == failure_page && s.borrowed == failure_page);
      assert(s.cancelled == 1 && !s.page_live && s.retired == failure_page + 1);
      if (fault == Fault::release || fault == Fault::sink_and_release ||
          fault == Fault::borrow_and_release) {
        assert(s.quarantined && s.retained && s.lease_live);
        s.fault = Fault::none;
        auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        assert(release_lease(&s, s.retained->value, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS);
        s.retained.reset();
        assert(!s.lease_live && s.retired == failure_page + 2);
      } else assert(!s.lease_live && !s.retained);
    }
  }
}
void lazy_and_capacity() {
  Scan s; s.empty=true; s.capacity_refusals=1;
  allocation::allocation_attempts=0; allocation::count_allocations=true; allocation::fail_allocations=true;
  auto result=run(s);
  allocation::fail_allocations=false; allocation::count_allocations=false;
  assert(result.pages==s.pages && result.capacity_retries==1 && s.borrowed==0);
  assert(allocation::allocation_attempts==0 && s.released==s.pages && s.retired==1);
}
void first_reservation_failure() {
  Scan s; allocation::fail_allocations=true; bool raised=false;
  try { (void)run(s); } catch (StatusError const& e) { raised=e.status()==CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED; }
  allocation::fail_allocations=false;
  assert(raised && s.borrowed==0 && s.released==1 && s.cancelled==1 && s.retired==1);
}
void successful_pages_reuse() {
  Scan s; allocation::allocation_attempts=0; allocation::count_allocations=true;
  auto result=run(s);
  allocation::count_allocations=false;
  std::printf("nonempty pages=%u host allocation attempts=%zu\n",s.pages,allocation::allocation_attempts);
  std::fflush(stdout);
  assert(result.pages==s.pages && s.sinks==s.pages && s.borrowed==s.pages && s.released==s.pages);
  assert(allocation::allocation_attempts==1);
}
void later_pages_survive_exhaustion() {
  Scan s; s.refuse_after_first=true; bool failed=false;
  try { (void)run(s); } catch (...) { failed=true; }
  allocation::fail_allocations=false;
  assert(!failed && s.sinks==s.pages && s.released==s.pages);
}
}
int main() {
  failure_order(); std::puts("PASS page/lease/cursor failure order");
  lazy_and_capacity(); std::puts("PASS lazy empty pages and capacity retry");
  first_reservation_failure(); std::puts("PASS reservation before first borrow");
  successful_pages_reuse(); std::puts("PASS successful page allocation reuse");
  later_pages_survive_exhaustion(); std::puts("PASS later pages during host allocation exhaustion");
}
