// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: checks that interop work runs after the work a producer stream
// already holds: wait_for orders a consumer stream after it, decode_wkb
// reads the column only after it, and copy_wkb_export returns before its
// reads of the export run, the export retained past them on success and on
// failure.
// Event failures retain CUresult; cleanup is attempted while the first
// failure remains authoritative.
// Does not own: decode results beyond the bytes the producer wrote
// (wkb_column_test) or gathers (pair_gather_test).
//
// A StreamGate holds the producer until the test opens it, so the
// producer's queued work provably has not run while the consumer side is
// checked.
#include "test_support.hpp"
#include <cugeo_geometry_cuda_test_support/stream_gate.hpp>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>
#include <atomic>
#include <cugeo/geometry/cudf_interop/interop/geometry_export.hpp>
#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>
#include <cugeo/geometry/cudf_interop/runtime/identity.hpp>
#include <cugeo/geometry/cudf_interop/runtime/resource.hpp>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <chrono>
#include <functional>
#include <future>
#include <thread>
#include <utility>

namespace {
// Driver-boundary fault injection keeps real event ownership and makes
// failures CUDA cannot safely provoke repeatable.
std::atomic<int> fail_step{0}, destroyed_events{0};
}
extern "C" CUresult CUDAAPI cuEventCreate(CUevent* event, unsigned flags) {
  if (fail_step == 1) return CUDA_ERROR_OUT_OF_MEMORY;
  return cugeo::geometry::cuda::test_support::next_symbol<decltype(&cuEventCreate)>("cuEventCreate")(event, flags);
}
extern "C" CUresult CUDAAPI cuEventRecord(CUevent event, CUstream stream) {
  if (fail_step == 2 || fail_step == 5) return CUDA_ERROR_INVALID_VALUE;
  return cugeo::geometry::cuda::test_support::next_symbol<decltype(&cuEventRecord)>("cuEventRecord")(event, stream);
}
extern "C" CUresult CUDAAPI cuStreamWaitEvent(CUstream stream, CUevent event, unsigned flags) {
  if (fail_step == 3) return CUDA_ERROR_INVALID_CONTEXT;
  return cugeo::geometry::cuda::test_support::next_symbol<decltype(&cuStreamWaitEvent)>("cuStreamWaitEvent")(stream, event, flags);
}
extern "C" CUresult CUDAAPI cuEventQuery(CUevent event) {
  if (fail_step == 6) return CUDA_ERROR_LAUNCH_FAILED;
  return cugeo::geometry::cuda::test_support::next_symbol<decltype(&cuEventQuery)>("cuEventQuery")(event);
}
extern "C" CUresult CUDAAPI cuEventSynchronize(CUevent event) {
  if (fail_step == 7) return CUDA_ERROR_LAUNCH_FAILED;
  return cugeo::geometry::cuda::test_support::next_symbol<decltype(&cuEventSynchronize)>("cuEventSynchronize")(event);
}
extern "C" CUresult CUDAAPI cuEventDestroy(CUevent event) {
  auto const result = cugeo::geometry::cuda::test_support::next_symbol<decltype(&cuEventDestroy)>("cuEventDestroy_v2")(event);
  ++destroyed_events;
  if (result == CUDA_SUCCESS && (fail_step == 4 || fail_step == 5)) return CUDA_ERROR_INVALID_HANDLE;
  return result;
}

namespace {
using namespace interop_test;
namespace interop = cugeo::geometry::cudf_interop;
// How long the producer stays blocked before the test opens the gate. A
// consumer that does not wait has finished its few-byte copies well within it.
constexpr auto kHold = std::chrono::milliseconds(100);

using cugeo::geometry::cuda::test_support::StreamGate;

void wait_for_orders_consumer() {
  rmm::cuda_stream producer, consumer;
  const auto mr = fixture_resource();
  rmm::device_buffer source(sizeof(int32_t), producer.value(), mr), copy(sizeof(int32_t), producer.value(), mr);
  check_runtime(cudaMemsetAsync(source.data(), 0, sizeof(int32_t), producer.value()));
  check_runtime(cudaMemsetAsync(copy.data(), 0, sizeof(int32_t), producer.value()));
  int32_t* seen = nullptr;
  check_runtime(cudaMallocHost(&seen, sizeof(int32_t)));
  std::unique_ptr<int32_t, decltype(&cudaFreeHost)> seen_owner(seen, &cudaFreeHost);
  *seen = -1;
  check_runtime(cudaStreamSynchronize(producer.value()));
  StreamGate closed(producer.value());
  require(closed.wait_entered(), "wait_for: the producer reaches the gate");
  check_runtime(cudaMemsetAsync(source.data(), 0x2A, sizeof(int32_t), producer.value()));
  interop::wait_for(cuda::stream_ref{consumer.value()}, cuda::stream_ref{producer.value()});
  check_runtime(cudaMemcpyAsync(copy.data(), source.data(), sizeof(int32_t), cudaMemcpyDeviceToDevice,
                                consumer.value()));
  check_runtime(cudaMemcpyAsync(seen, copy.data(), sizeof(int32_t), cudaMemcpyDeviceToHost, consumer.value()));
  std::this_thread::sleep_for(kHold);
  require(closed.held() && cudaStreamQuery(consumer.value()) == cudaErrorNotReady,
      "wait_for: consumer work does not start before the producer's queued work");
  closed.open();
  check_runtime(cudaStreamSynchronize(consumer.value()));
  require(!closed.expired(), "wait_for: the gate held until the test opened it");
  require(*seen == 0x2A2A2A2A, "wait_for: the consumer reads the value the producer's queued work wrote");
}

void event_failures_retain_status_and_cleanup() {
  rmm::cuda_stream producer, consumer;
  const CUresult expected[]{CUDA_SUCCESS, CUDA_ERROR_OUT_OF_MEMORY, CUDA_ERROR_INVALID_VALUE,
                            CUDA_ERROR_INVALID_CONTEXT, CUDA_ERROR_INVALID_HANDLE, CUDA_ERROR_INVALID_VALUE};
  for (int step = 0; step != 6; ++step) {
    destroyed_events = 0;
    fail_step = step;
    auto result = CUDA_SUCCESS;
    try {
      interop::wait_for(cuda::stream_ref{consumer.value()}, cuda::stream_ref{producer.value()});
    } catch (interop::driver_error const& error) {
      result = error.status();
    }
    fail_step = 0;
    require(result == expected[step], "event handoff retains first driver failure");
    require(destroyed_events == (step == 1 ? 0 : 1), "created event is retired on success and failure");
  }
  check_runtime(cudaStreamSynchronize(consumer.value()));
}

void decode_reads_after_producer() {
  rmm::cuda_stream producer;
  const auto mr = fixture_resource();
  const auto expected = point(3, 4);
  auto column = bytes({expected}, {true}, false, producer.value());
  auto* chars = const_cast<char*>(cudf::strings_column_view(column->view()).chars_begin(cuda::stream_ref{producer.value()}));
  check_runtime(cudaMemsetAsync(chars, 0, expected.size(), producer.value()));
  char* staged = nullptr;
  check_runtime(cudaMallocHost(&staged, expected.size()));
  std::unique_ptr<char, decltype(&cudaFreeHost)> staged_owner(staged, &cudaFreeHost);
  std::memcpy(staged, expected.data(), expected.size());
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<interop::spatial_session> session;
  require(interop::spatial_session::open(options(64ull << 20, 8ull << 20, 16),
              interop::describe_resource(rmm::mr::cuda_memory_resource{}, cuda::stream_ref{producer.value()}), &session,
              &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
      std::string{"session opens: "} + diagnostic.message);
  check_runtime(cudaStreamSynchronize(producer.value()));
  cugeo_geometry_cuda_geometry* raw = nullptr;
  interop::wkb_decode decoded;
  {
    StreamGate closed(producer.value());
    require(closed.wait_entered(), "decode_wkb: the producer reaches the gate");
    check_runtime(cudaMemcpyAsync(chars, staged, expected.size(), cudaMemcpyHostToDevice, producer.value()));
    auto running = std::async(std::launch::async, [&] {
      check_runtime(cudaSetDevice(0));
      return interop::decode_wkb(session->get(), session->cuda_context(), session->device(), column->view(),
          interop::wkb_family::point, interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 0),
          cuda::stream_ref{producer.value()}, mr, &raw, &diagnostic);
    });
    std::this_thread::sleep_for(kHold);
    require(closed.held(), "decode_wkb: the producer is still held when the test opens the gate");
    closed.open();
    decoded = running.get();
    require(!closed.expired(), "decode_wkb: the gate held until the test opened it");
  }
  cugeo::geometry::cuda::geometry geometry(raw);
  require(decoded.status == CUGEO_GEOMETRY_CUDA_SUCCESS && !decoded.mismatch && geometry,
      std::string{"decode_wkb: the producer's bytes decode: "} + diagnostic.message);
  std::unique_ptr<cudf::column> exported;
  require(interop::export_wkb(session->get(), geometry.get(), 1, cuda::stream_ref{producer.value()}, mr, &exported, &diagnostic) ==
              CUGEO_GEOMETRY_CUDA_SUCCESS,
      std::string{"export: "} + diagnostic.message);
  const auto rows = strings(exported->view(), producer.value());
  require(rows.size() == 1 && rows[0] == expected,
      "decode_wkb: the geometry holds the bytes the producer's queued work wrote");
}

// A two-row WKB export of `points` on `stream`, with its session and
// geometry, ready on every stream.
struct ExportFixture final {
  std::unique_ptr<interop::spatial_session> session;
  cugeo::geometry::cuda::geometry geometry;
  std::shared_ptr<interop::geometry_export> exported;
};

ExportFixture export_fixture(const std::vector<std::string>& points, cudaStream_t stream) {
  ExportFixture fixture;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require(interop::spatial_session::open(options(64ull << 20, 8ull << 20, 16),
              interop::describe_resource(rmm::mr::cuda_memory_resource{}, cuda::stream_ref{stream}),
              &fixture.session, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
      std::string{"session opens: "} + diagnostic.message);
  auto column = bytes(points, std::vector<bool>(points.size(), true), false, stream);
  cugeo_geometry_cuda_geometry* raw = nullptr;
  const auto decoded = interop::decode_wkb(fixture.session->get(), fixture.session->cuda_context(),
      fixture.session->device(), column->view(), interop::wkb_family::point,
      interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 0), cuda::stream_ref{stream}, fixture_resource(), &raw,
      &diagnostic);
  fixture.geometry = cugeo::geometry::cuda::geometry(raw);
  require(decoded.status == CUGEO_GEOMETRY_CUDA_SUCCESS && fixture.geometry, std::string{"decode: "} + diagnostic.message);
  fixture.exported = std::make_shared<interop::geometry_export>();
  require(fixture.exported->run(fixture.session->get(), fixture.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, 0, points.size(), 0, 0, {}, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
          std::string{"export: "} + diagnostic.message);
  check_runtime(cudaStreamSynchronize(stream));
  return fixture;
}

// copy_wkb_export enqueues its copy behind a closed gate and returns while
// the gate still holds the stream: no host wait. The caller drops its export;
// the retention keeps it until the stream passes the copy, and the column
// then holds the export's rows.
void copy_returns_before_its_reads_and_retains_the_export() {
  for (bool wide : {false,true}) {
    interop::wkb_copy_bounds bounds{.keep_int64=wide};
    if (wide) bounds.row.reset();
    rmm::cuda_stream stream;
    const std::vector<std::string> points{point(1,2),point(3,4)};
    std::vector<ExportFixture> chunks;
    std::vector<std::weak_ptr<const interop::geometry_export>> watched;
    for (int i=0;i<3;++i) {
      chunks.push_back(export_fixture(points,stream.value()));
      watched.push_back(chunks.back().exported);
    }
    rmm::mr::cuda_async_memory_resource pool;
    size_t live_bytes=0;
    auto memory=rmm::mr::callback_memory_resource(
        [&](size_t bytes,cuda::stream_ref stream,void*) -> void* {
          auto* pointer=pool.allocate(stream,bytes,256);live_bytes+=bytes;return pointer;
        },
        [&](void* pointer,size_t bytes,cuda::stream_ref stream,void*) {
          pool.deallocate(stream,pointer,bytes,256);live_bytes-=bytes;
        });
    interop::stream_retention retention;
    std::vector<std::unique_ptr<cudf::column>> copies;
    StreamGate closed(std::chrono::seconds(5));
    check_runtime(closed.hold(stream.value()));
    require(closed.wait_entered(),"copy_wkb_export: the stream reaches the gate");
    for (auto& chunk:chunks) {
      auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      std::unique_ptr<cudf::column> out;
      const auto status=interop::copy_wkb_export(std::move(chunk.exported),bounds,std::nullopt,
          cuda::stream_ref{stream.value()},memory,retention,&out,&diagnostic);
      require(status==CUGEO_GEOMETRY_CUDA_SUCCESS && out,std::string{"copy_wkb_export: "}+diagnostic.message);
      copies.push_back(std::move(out));
    }
    const bool held_at_return=closed.held();
    retention.release_completed();
    const bool retained_while_held=std::all_of(watched.begin(),watched.end(),[](auto const& p){return !p.expired();});
    closed.open();
    check_runtime(cudaStreamSynchronize(stream.value()));
    require(held_at_return,"copy_wkb_export: successive chunks return before any queued read completes");
    require(retained_while_held,"copy_wkb_export: all pending chunk owners outlive their reads");
    require(!closed.expired(),"copy_wkb_export: the gate held until the test opened it");
    for (auto const& out:copies) {
      require(strings(out->view(),stream.value())==
                  std::vector<std::optional<std::string>>{points.begin(),points.end()},
              "copy_wkb_export: every chunk owns the exported rows");
      require(cudf::strings_column_view(out->view()).offsets().type().id()==
                  (wide ? cudf::type_id::INT64 : cudf::type_id::INT32),"copy preserves the requested offset width");
    }
    retention.release_completed();
    require(std::all_of(watched.begin(),watched.end(),[](auto const& p){return p.expired();}),
            "copy_wkb_export: completed chunks release every export");
    copies.clear();
    check_runtime(cudaStreamSynchronize(stream.value()));
    require(live_bytes==0,"copy_wkb_export: last column release returns the copy's memory");
  }
}

// An output allocation of copy_wkb_export fails after the offset copy has
// queued its reads of the export behind the gate. The exception reaches the
// caller while the reads are queued, and the retention holds the export past
// them.
void failed_copy_retains_the_export_past_its_reads() {
  for (bool wide : {false,true}) {
    interop::wkb_copy_bounds bounds{.keep_int64=wide};
    if (wide) bounds.row.reset();
  rmm::cuda_stream stream;
  // Stream-ordered frees: a cudaFree would synchronize the device during the
  // unwind and hide a copy that does not retain.
  rmm::mr::cuda_async_memory_resource pool;
  auto output_allocations = 0;
  auto failing_output = rmm::mr::callback_memory_resource(
      [&](std::size_t size, cuda::stream_ref s, void*) -> void* {
        if (++output_allocations == 2) throw rmm::out_of_memory("fixture output allocation");
        return pool.allocate(s, size, 256);
      },
      [&](void* pointer, std::size_t size, cuda::stream_ref s, void*) { pool.deallocate(s, pointer, size, 256); });
  auto fixture = export_fixture({point(1, 2), point(3, 4)}, stream.value());
  std::weak_ptr<const interop::geometry_export> watched = fixture.exported;
  interop::stream_retention retention;
  StreamGate closed(std::chrono::seconds(5));
  check_runtime(closed.hold(stream.value()));
  require(closed.wait_entered(), "copy_wkb_export: the stream reaches the gate");
  bool thrown = false, held_at_throw = false, retained_at_throw = false;
  try {
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    std::unique_ptr<cudf::column> out;
    (void)interop::copy_wkb_export(std::move(fixture.exported), bounds, std::nullopt, cuda::stream_ref{stream.value()},
                                   failing_output, retention, &out, &diagnostic);
  } catch (const rmm::out_of_memory&) {
    thrown = true;
    held_at_throw = closed.held();
    retention.release_completed();
    retained_at_throw = !watched.expired() && retention.pending() == 1;
  }
  closed.open();
  check_runtime(cudaStreamSynchronize(stream.value()));
  require(thrown && output_allocations == 2, "copy_wkb_export: the second output allocation fails");
  require(held_at_throw, "copy_wkb_export: the throw reaches the caller while the reads are queued");
  require(retained_at_throw, "copy_wkb_export: the retention holds the export past the throw");
  require(!closed.expired(), "copy_wkb_export: the gate held until the test opened it");
  retention.release_completed();
  require(watched.expired() && retention.pending() == 0,
          "copy_wkb_export: the export is released once the stream passed the reads");
  }
}

// A retention whose event cannot be created waits for the stream instead and
// releases the owner at once. One whose stream is held keeps the owner, and
// its destructor waits for the stream before releasing it: a thread opens the
// gate after kHold and finds the owner still held.
void retention_falls_back_to_a_wait() {
  rmm::cuda_stream stream;
  auto owner = std::make_shared<int>(1);
  std::weak_ptr<const void> watched = owner;
  {
    interop::stream_retention retention;
    fail_step = 1;
    retention.retain(cuda::stream_ref{stream.value()}, std::move(owner));
    fail_step = 0;
    require(watched.expired() && retention.pending() == 0,
            "stream_retention: a failed event waits for the stream and releases the owner");
  }
  owner = std::make_shared<int>(2);
  watched = owner;
  StreamGate closed(std::chrono::seconds(5));
  check_runtime(closed.hold(stream.value()));
  require(closed.wait_entered(), "stream_retention: the stream reaches the gate");
  std::future<bool> held_at_open;
  {
    interop::stream_retention retention;
    retention.retain(cuda::stream_ref{stream.value()}, std::move(owner));
    retention.release_completed();
    require(!watched.expired() && retention.pending() == 1,
            "stream_retention: an owner is held while its stream is held");
    held_at_open = std::async(std::launch::async, [&] {
      std::this_thread::sleep_for(kHold);
      const bool held = !watched.expired();
      closed.open();
      return held;
    });
  }
  require(held_at_open.get(), "stream_retention: the destructor holds the owner until the stream passes");
  require(watched.expired(), "stream_retention: the destructor releases the owner");
  require(!closed.expired(), "stream_retention: the gate held until the test opened it");
}
void retention_retires_completed_prefix_before_stream_tail() {
  rmm::cuda_stream first, second;
  interop::stream_retention retention;
  StreamGate prefix(std::chrono::seconds(5)), tail(std::chrono::seconds(5));
  check_runtime(prefix.hold(first.value()));
  require(prefix.wait_entered(), "retention: the pending prefix reaches its gate");
  auto first_owner = std::make_shared<int>(1);
  std::weak_ptr<const void> first_watched = first_owner;
  retention.retain(cuda::stream_ref{first.value()}, std::move(first_owner));
  auto second_owner = std::make_shared<int>(2);
  std::weak_ptr<const void> second_watched = second_owner;
  retention.retain(cuda::stream_ref{second.value()}, std::move(second_owner));
  check_runtime(cudaStreamSynchronize(second.value()));
  retention.release_completed();
  require(!first_watched.expired() && !second_watched.expired() && prefix.held() && !prefix.expired(),
      "retention: a pending oldest event holds both owners without waiting");
  check_runtime(tail.hold(first.value()));
  prefix.open();
  require(tail.wait_entered(), "retention: the stream reaches the tail after its retained event");
  retention.release_completed();
  require(first_watched.expired() && second_watched.expired() && tail.held() && !tail.expired(),
      "retention: completed owners retire before later stream work completes");
  tail.open();
  check_runtime(cudaStreamSynchronize(first.value()));
}

void retention_quarantines_failed_completion_checks() {
  rmm::cuda_stream stream;
  for (int step : {6, 7}) {
    StreamGate prefix(std::chrono::seconds(5));
    if (step == 6) {
      check_runtime(prefix.hold(stream.value()));
      require(prefix.wait_entered(), "retention: the failing query's prefix is pending");
    }
    std::weak_ptr<const void> watched;
    {
      interop::stream_retention retention;
      auto owner = std::make_shared<int>(step);
      watched = owner;
      retention.retain(cuda::stream_ref{stream.value()}, std::move(owner));
      if (step == 7) check_runtime(cudaStreamSynchronize(stream.value()));
      fail_step = step;
      retention.release_completed();
      fail_step = 0;
      require(!watched.expired(), "retention: a failed completion check keeps its owner alive");
    }
    require(!watched.expired(), "retention: failed completion storage outlives the retention object");
    if (step == 6) {
      require(prefix.held() && !prefix.expired(), "retention: an unsuccessful query does not wait for its event");
      prefix.open();
      check_runtime(cudaStreamSynchronize(stream.value()));
    }
  }
}
} // namespace

int main() {
  init_device();
  const std::pair<const char*, std::function<void()>> cases[] = {
      {"wait_for_orders_consumer", wait_for_orders_consumer},
      {"event_failures_retain_status_and_cleanup", event_failures_retain_status_and_cleanup},
      {"decode_reads_after_producer", decode_reads_after_producer},
      {"copy_returns_before_its_reads_and_retains_the_export",
       copy_returns_before_its_reads_and_retains_the_export},
      {"failed_copy_retains_the_export_past_its_reads", failed_copy_retains_the_export_past_its_reads},
      {"retention_falls_back_to_a_wait", retention_falls_back_to_a_wait},
      {"retention_retires_completed_prefix_before_stream_tail", retention_retires_completed_prefix_before_stream_tail},
      {"retention_quarantines_failed_completion_checks", retention_quarantines_failed_completion_checks},
  };
  return run_cases(cases);
}
