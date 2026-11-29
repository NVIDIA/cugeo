// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The re-scannable chunk stream on a live context. A REWINDABLE producer
// rewinds through StreamedInputFeed at any chunk boundary, including after the
// end, and the second pass binds the same chunks (rows, first source rows and
// order) from chunk 0. A FORWARD_ONLY producer declares that it cannot, and
// the feed reports it as not rewindable. A complete (non-streamed) input is
// trivially rewindable. The stream header's replay declaration is validated
// by cugeo_geometry_cudf_execute_streamed before any chunk is pulled, and a producer that
// fails to rewind, or rewinds to a different first row, fails the execution.
// A producer that rewinds to other chunk boundaries (the same rows in the same
// order, cut elsewhere, or with an empty chunk added or dropped) fails with
// CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH at the first chunk that differs, while a pass that
// stopped mid-stream may be followed by one that goes further.
// The feed counts its rewinds, and its chunk observer sees the first pass
// only. Multiple Reads keep their own required fields and separately bound
// resident tables, including after producer failures and early EOF.
#include "live_stage_support.hpp"

#include "api_boundary.hpp"
#include "context_core.hpp"
#include "execute_preflight.hpp"
#include "native_bound_field_resolver.hpp"
#include "program_records.hpp"
#include "stage_plan/stage_binding.hpp"
#include "stage_plan/stage_plan.hpp"
#include "streamed_input.hpp"

#include <cuda_runtime_api.h>

#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace detail = cugeo::geometry::cudf::detail;

// Chunks [0,17) [17,17) [17,30) [30,48): the empty chunk is admitted by the
// chunk-stream contract and must survive a rewind like any other.
std::vector<std::size_t> const kBounds{0, 17, 17, 30, oracle::kTripRows};

struct Producer final {
  std::vector<cugeo_geometry_cudf_table*> tables;
  std::vector<std::uint64_t> firsts;
  std::size_t next{1};
  std::size_t pulls{};
  std::size_t rewinds{};
  cugeo_geometry_cudf_status rewind_status{CUGEO_GEOMETRY_CUDF_SUCCESS};
  cugeo_geometry_cudf_status next_status{CUGEO_GEOMETRY_CUDF_SUCCESS};
  // After a rewind, report this first row for chunk 0 instead of its own.
  std::optional<std::uint64_t> rewound_first;
  // When set, a rewind swaps these chunks in (a producer that breaks the
  // same-boundaries rewind contract).
  std::vector<cugeo_geometry_cudf_table*> replay_tables;
  std::vector<std::uint64_t> replay_firsts;
};

cugeo_geometry_cudf_status producer_next(void* state, cugeo_geometry_cudf_table** chunk, std::uint64_t* first,
                           cugeo_geometry_cudf_diagnostic*) {
  auto* producer = static_cast<Producer*>(state);
  ++producer->pulls;
  if (producer->next_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    *chunk = nullptr;
    return producer->next_status;
  }
  if (producer->next >= producer->tables.size()) {
    *chunk = nullptr;
    *first = 0;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  auto* table = producer->tables[producer->next];
  cugeo_geometry_cudf_table_retain(table);
  *chunk = table;
  *first = producer->firsts[producer->next];
  if (producer->next == 0 && producer->rewound_first.has_value()) {
    *first = *producer->rewound_first;
  }
  ++producer->next;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status producer_rewind(void* state, cugeo_geometry_cudf_diagnostic* diagnostic) {
  auto* producer = static_cast<Producer*>(state);
  ++producer->rewinds;
  if (producer->rewind_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    std::snprintf(diagnostic->message, sizeof(diagnostic->message),
                  "the source was deleted");
    diagnostic->status = producer->rewind_status;
    return producer->rewind_status;
  }
  producer->next = 0;
  if (!producer->replay_tables.empty()) {
    std::swap(producer->tables, producer->replay_tables);
    std::swap(producer->firsts, producer->replay_firsts);
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

// A FILTER, optionally attached to a streamed COUNT with other fields and a
// separately bound resident COUNT of the same source.
class Prepared final {
 public:
  Prepared(Context const& context, cugeo_geometry_cudf_table* first, bool group) : context_(context), group_(group) {
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({trip::kId, trip::kTip}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const filtered = b.filter(read, sb::is_null(b, b.field_in(read, trip::kTip)));
    auto output = filtered;
    std::vector<std::pair<std::uint64_t, cugeo_geometry_cudf_table*>> reads{{read, first}};
    if (group) {
      auto const body = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kFare}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
      auto const count = b.aggregate(body, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                     {{980, "n", sb::int64(false)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      output = b.constant_join(output, count);
      resident_ = import_trip(context, 0, oracle::kTripRows);
      auto const resident_read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kTip}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
      auto const resident_count = b.aggregate(resident_read, {},
          {{AggKind::COUNT_ROWS, 0, sb::int64(false)}}, {{981, "resident", sb::int64(false)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      output = b.constant_join(output, resident_count);
      // Descriptor order differs from the program's binding-slot order.
      reads = {{body, first}, {resident_read, resident_}, {read, first}};
    }
    b.result(output);
    b.set_backend_digest(context.backend);
    auto const descriptor = b.finish();
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_program_compile_records(context.value, &descriptor, &program_, &diag) ==
              CUGEO_GEOMETRY_CUDF_SUCCESS,
          "compile: %s", diag.message);
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_info);
    diag = diagnostic();
    CHECK(cugeo_geometry_cudf_program_get_info(program_, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "program info");
    for (auto const& [read_id, table] : reads) {
      auto input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
      input.input_id = bytes(sb::kTrip);
      input.read_id = read_id;
      input.table = table;
      auto table_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
      diag = diagnostic();
      CHECK(cugeo_geometry_cudf_table_get_info(table, &table_info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "table info");
      input.table_version = table_info.table_version;
      input.table_owner = table_info.table_owner;
      inputs_.push_back(input);
    }
    desc_ = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execute_desc);
    desc_.expected_program_identity = info.program_identity;
    desc_.result_version = next_identity();
    desc_.result_owner = next_identity();
    desc_.result_row_domain_version = next_identity();
    desc_.result_row_domain_owner = next_identity();

    desc_.result_contract.algorithm = CUGEO_GEOMETRY_CUDF_DIGEST_SHA256;
    desc_.result_contract.result_contract = info.result_contract_digest;
    desc_.result_contract.physical_program_seal = info.physical_program_seal;
    desc_.input_count = inputs_.size();
    desc_.inputs = inputs_.data();
    std::array<std::uint64_t, 4> const ceilings{
        context.info.input_device_bytes, context.info.spatial_device_bytes,
        context.info.relational_device_bytes, context.info.export_device_bytes};
    for (std::size_t i = 0; i < envelopes_.size(); ++i) {
      envelopes_[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_memory_envelope);
      envelopes_[i].domain = static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + i);
      envelopes_[i].bytes = ceilings[i];
    }
    desc_.envelope_count = envelopes_.size();
    desc_.envelopes = envelopes_.data();
    plan_ = std::make_unique<detail::stage::StagePlan>(program_->descriptor());
    binder_ = std::make_unique<detail::stage::StageBinder>(*program_, *plan_, resource());
  }
  Prepared(Prepared const&) = delete;
  Prepared& operator=(Prepared const&) = delete;
  ~Prepared() {
    binder_.reset();
    plan_.reset();
    cugeo_geometry_cudf_program_release(program_);
    if (resident_ != nullptr) cugeo_geometry_cudf_table_release(resident_);
  }

  std::pmr::memory_resource* resource() const { return context_.value->memory_resource(); }

  std::unique_ptr<detail::ProgramTableBinding> binding() {
    auto preflight =
        detail::validate_execute(context_.value, program_, &desc_, resource(),
                                 detail::real_binding_native_ops(), &binder_->hook());
    return preflight->take_binding();
  }

  std::unique_ptr<detail::StreamedInputFeed> feed(cugeo_geometry_cudf_table_chunk_stream const& stream) {
    return std::make_unique<detail::StreamedInputFeed>(context_.value, program_, desc_, stream,
                                                       binding(), resource(),
                                                       &binder_->hook());
  }

  std::unique_ptr<detail::StreamedInputFeed> complete() {
    return std::make_unique<detail::StreamedInputFeed>(binding());
  }

  cugeo_geometry_cudf_status execute_streamed(cugeo_geometry_cudf_table_chunk_stream const& stream, std::string& message) {
    cugeo_geometry_cudf_result* result = nullptr;
    auto diag = diagnostic();
    auto const status =
        cugeo_geometry_cudf_execute_streamed(context_.value, program_, &desc_, &stream, nullptr, 0, &result, &diag);
    message = diag.message;
    if (result != nullptr) {
      auto const host = to_host(result);
      CHECK(host.names == (group_ ? std::vector<std::string>{"id", "tip", "n", "resident"}
                                 : std::vector<std::string>{"id", "tip"}), "complete result names");
      CHECK(host.columns.size() == (group_ ? 4u : 2u) &&
                host.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && !host.columns[0].nullable &&
                host.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && host.columns[1].nullable,
            "complete filtered schema");
      std::vector<std::int64_t> expected, actual;
      for (std::size_t row = 0; row < oracle::kTripRows; ++row) {
        if (!oracle::kTripTip[row].has_value()) expected.push_back(*oracle::kTripId[row]);
      }
      for (std::size_t row = 0; row < host.rows; ++row) {
        CHECK(host.columns[0].valid(row) && !host.columns[1].valid(row), "complete filtered row");
        actual.push_back(host.columns[0].integer(row));
        for (std::size_t col = 2; col < host.columns.size(); ++col) {
          CHECK(host.columns[col].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && !host.columns[col].nullable &&
                    host.columns[col].valid(row) && host.columns[col].integer(row) ==
                        static_cast<std::int64_t>(oracle::kTripRows), "complete grouped/resident scalar");
        }
      }
      std::sort(actual.begin(), actual.end());
      std::sort(expected.begin(), expected.end());
      CHECK(actual == expected, "full independent input-model rows");
      cugeo_geometry_cudf_result_release(result);
    }
    return status;
  }

 private:
  Context const& context_;
  cugeo_geometry_cudf_program* program_{};
  bool group_{};
  cugeo_geometry_cudf_table* resident_{};
  std::vector<cugeo_geometry_cudf_execution_input> inputs_;
  cugeo_geometry_cudf_execute_desc desc_{};
  std::array<cugeo_geometry_cudf_memory_envelope, 4> envelopes_{};
  std::unique_ptr<detail::stage::StagePlan> plan_;
  std::unique_ptr<detail::stage::StageBinder> binder_;
};

cugeo_geometry_cudf_table_chunk_stream stream_of(Producer& producer, std::uint32_t replay) {
  auto stream = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_chunk_stream);
  stream.replay = replay;
  stream.input_ordinal = 0;
  stream.total_rows = oracle::kTripRows;
  stream.first_source_row = producer.firsts.front();
  stream.state = &producer;
  stream.next = producer_next;
  stream.rewind = replay == CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE ? producer_rewind : nullptr;
  return stream;
}

std::size_t streamed_slot(detail::StreamedInputFeed const& feed, cugeo_geometry_cudf_table const* first) {
  auto const& inputs = feed.binding().inputs();
  for (std::size_t slot = 0; slot < inputs.size(); ++slot) {
    if (inputs[slot].table == first) return slot;
  }
  CHECK(false, "streamed slot");
  return 0;
}

struct Seen final {
  std::uint64_t chunk, first, rows;
  cugeo_geometry_cudf_table const* table;
  bool operator==(Seen const&) const = default;
};

Seen current(detail::StreamedInputFeed const& feed, std::size_t slot) {
  return {feed.chunk(), feed.first_source_row(), feed.chunk_rows(),
          feed.binding().inputs()[slot].table};
}

// Advances from the current chunk to the end, recording every chunk.
std::vector<Seen> drain(detail::StreamedInputFeed& feed, std::size_t slot,
                        ::cuda::stream_ref stream) {
  std::vector<Seen> seen;
  feed.select_streamed_input(slot);
  seen.push_back(current(feed, slot));
  while (feed.advance(stream)) {
    feed.select_streamed_input(slot);
    seen.push_back(current(feed, slot));
  }
  return seen;
}

void rewindable_stream_replays_the_same_chunks(Context const& context, Producer& producer, bool group) {
  Prepared prepared{context, producer.tables.front(), group};
  auto const cuda_stream = ::cuda::stream_ref{cudaStream_t{}};
  producer.next = 1;
  producer.pulls = producer.rewinds = 0;
  auto const header = stream_of(producer, CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE);
  auto feed = prepared.feed(header);
  CHECK(feed->rewindable(), "a REWINDABLE stream is rewindable");
  // The chunk observer sees the first pass only: its totals describe the
  // input, not the passes over it.
  std::size_t observed{};
  feed->observe_chunks([](void* state, std::uint64_t) { ++*static_cast<std::size_t*>(state); },
                       &observed);
  auto const slot = streamed_slot(*feed, producer.tables.front());

  std::vector<Seen> expected;
  for (std::size_t i = 0; i < producer.tables.size(); ++i) {
    expected.push_back({i, producer.firsts[i],
                        kBounds[i + 1] - kBounds[i], producer.tables[i]});
  }
  auto const first_pass = drain(*feed, slot, cuda_stream);
  CHECK(first_pass == expected, "first pass chunks");
  CHECK(feed->consumed_rows() == oracle::kTripRows, "first pass coverage");

  // After the end of the stream.
  feed->rewind(cuda_stream);
  CHECK(producer.rewinds == 1, "one rewind");
  CHECK(drain(*feed, slot, cuda_stream) == expected, "second pass after the end");

  // Mid-stream, at chunk 2 (after the empty chunk), then twice in a row.
  feed->rewind(cuda_stream);
  feed->select_streamed_input(slot);
  CHECK(feed->advance(cuda_stream) && feed->advance(cuda_stream), "reach chunk 2");
  CHECK(current(*feed, slot) == expected[2], "chunk 2 before the rewind");
  feed->rewind(cuda_stream);
  feed->rewind(cuda_stream);
  CHECK(producer.rewinds == 4 && feed->rewinds() == 4, "four rewinds");
  CHECK(drain(*feed, slot, cuda_stream) == expected, "third pass after a mid-stream rewind");
  CHECK(observed == expected.size(), "the observer saw %zu chunks, want %zu (first pass)",
        observed, expected.size());
  CHECK(feed->total_rows() == oracle::kTripRows, "declared rows");
  std::cout << "rewindable stream: 3 rewinds replay " << expected.size()
            << " chunks, pulls " << producer.pulls << '\n';
}

void forward_only_stream_is_not_rewindable(Context const& context, Producer& producer, bool group) {
  Prepared prepared{context, producer.tables.front(), group};
  auto const cuda_stream = ::cuda::stream_ref{cudaStream_t{}};
  producer.next = 1;
  producer.rewinds = 0;
  auto const header = stream_of(producer, CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY);
  auto feed = prepared.feed(header);
  CHECK(!feed->rewindable(), "a FORWARD_ONLY stream is not rewindable");
  auto const slot = streamed_slot(*feed, producer.tables.front());
  CHECK(drain(*feed, slot, cuda_stream).size() == producer.tables.size(),
        "forward-only pass");
  bool refused = false;
  try {
    feed->rewind(cuda_stream);
  } catch (detail::StatusError const& error) {
    refused = error.status() == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE &&
              std::strcmp(error.what(), "rewind of a forward-only input") == 0;
  }
  CHECK(refused && producer.rewinds == 0, "rewind of a forward-only feed is refused");

  // A complete input is its own only chunk and always rewindable.
  auto complete = prepared.complete();
  CHECK(complete->rewindable(), "a complete input is rewindable");
  complete->select_streamed_input(slot);
  CHECK(!complete->advance(cuda_stream), "one complete chunk");
  complete->rewind(cuda_stream);
  CHECK(complete->chunk() == 0 && complete->chunk_rows() == kBounds[1],
        "complete input after rewind");
  std::cout << "forward-only stream: not rewindable; complete input: rewindable\n";
}

void rewind_failures_fail_the_feed(Context const& context, Producer& producer, bool group) {
  Prepared prepared{context, producer.tables.front(), group};
  auto const cuda_stream = ::cuda::stream_ref{cudaStream_t{}};
  auto const slot_of = [&](detail::StreamedInputFeed const& feed) {
    return streamed_slot(feed, producer.tables.front());
  };
  {
    producer.next = 1;
    producer.rewind_status = CUGEO_GEOMETRY_CUDF_IO_ERROR;
    auto const header = stream_of(producer, CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE);
    auto feed = prepared.feed(header);
    auto const slot = slot_of(*feed);
    drain(*feed, slot, cuda_stream);
    bool failed = false;
    try {
      feed->rewind(cuda_stream);
    } catch (detail::StatusError const& error) {
      failed = error.status() == CUGEO_GEOMETRY_CUDF_IO_ERROR &&
               std::strcmp(error.what(), "the source was deleted") == 0;
    }
    CHECK(failed, "a failed rewind carries the producer's status and message");
    producer.rewind_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  {
    producer.next = 1;
    producer.rewound_first = 1;
    auto const header = stream_of(producer, CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE);
    auto feed = prepared.feed(header);
    auto const slot = slot_of(*feed);
    drain(*feed, slot, cuda_stream);
    bool failed = false;
    try {
      feed->rewind(cuda_stream);
    } catch (detail::StatusError const& error) {
      failed = error.status() == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH;
    }
    CHECK(failed, "a rewind to a different first row is a length mismatch");
    producer.rewound_first.reset();
  }
  std::cout << "rewind failures: producer status and first-row mismatch fail\n";
}

Producer producer_of(Context const& context, std::vector<std::size_t> const& bounds) {
  Producer producer;
  append_chunks(producer, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  return producer;
}

void release(Producer& producer) {
  for (auto* table : producer.tables) cugeo_geometry_cudf_table_release(table);
  for (auto* table : producer.replay_tables) cugeo_geometry_cudf_table_release(table);
  producer.tables.clear();
  producer.replay_tables.clear();
}

// Runs one full pass, rewinds into `replayed` boundaries and drains again;
// returns the status of the failure ("" and SUCCESS when both passes agree).
std::pair<cugeo_geometry_cudf_status, std::string> rewind_into(Context const& context,
                                                 std::vector<std::size_t> const& first,
                                                 std::vector<std::size_t> const& replayed,
                                                 bool stop_early, bool group) {
  auto producer = producer_of(context, first);
  auto alternate = producer_of(context, replayed);
  producer.replay_tables = std::move(alternate.tables);
  producer.replay_firsts = std::move(alternate.firsts);
  alternate.tables.clear();
  cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  std::string message;
  {
    Prepared prepared{context, producer.tables.front(), group};
    auto const cuda_stream = ::cuda::stream_ref{cudaStream_t{}};
    auto const header = stream_of(producer, CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE);
    auto feed = prepared.feed(header);
    auto const slot = streamed_slot(*feed, producer.tables.front());
    try {
      if (stop_early) {
        feed->select_streamed_input(slot);
        CHECK(feed->advance(cuda_stream), "advance before an early rewind");
      } else {
        drain(*feed, slot, cuda_stream);
      }
      feed->rewind(cuda_stream);
      drain(*feed, slot, cuda_stream);
    } catch (detail::StatusError const& error) {
      status = error.status();
      message = error.what();
    }
  }
  release(producer);
  return {status, message};
}

void rewound_boundaries_are_verified(Context const& context, bool group) {
  struct Case final {
    char const* name;
    std::vector<std::size_t> first, replayed;
    char const* message;
  };
  std::vector<std::size_t> const trailing_empty{0, 17, 17, 30, 48, 48};
  Case const cases[] = {
      {"one chunk", kBounds, {0, 48}, "rewound streamed input changed its chunk boundaries"},
      {"other cuts", kBounds, {0, 5, 25, 48},
       "rewound streamed input changed its chunk boundaries"},
      {"empty chunk dropped", kBounds, {0, 17, 30, 48},
       "rewound streamed input changed its chunk boundaries"},
      {"empty chunk added", kBounds, {0, 17, 17, 17, 30, 48},
       "rewound streamed input changed its chunk boundaries"},
      {"trailing empty chunk added", kBounds, trailing_empty,
       "rewound streamed input changed its chunk count"},
      {"trailing empty chunk dropped", trailing_empty, kBounds,
       "rewound streamed input changed its chunk count"},
  };
  for (auto const& item : cases) {
    auto const [status, message] = rewind_into(context, item.first, item.replayed, false, group);
    if (status != CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH || message != item.message) {
      std::cerr << item.name << ": status " << status << " message: " << message << '\n';
    }
    CHECK(status == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH && message == item.message,
          "rewound boundaries: %s", item.name);
  }
  // The same boundaries replay, also after a first pass that stopped early.
  for (auto const stop_early : {false, true}) {
    auto const [status, message] = rewind_into(context, kBounds, kBounds, stop_early, group);
    CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS, "same boundaries replay: %s", message.c_str());
  }
  // A first pass that stopped at chunk 1 records chunks 0 and 1 only; a
  // replay that differs later is not caught by that record, but one that
  // differs within it is.
  {
    auto const [status, message] = rewind_into(context, kBounds, {0, 5, 25, 48}, true, group);
    CHECK(status == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "early-stopped pass still checks chunk 0: %s",
          message.c_str());
  }
  std::cout << "rewound boundaries: " << std::size(cases)
            << " changed chunkings refused, same chunkings replay\n";
}

void chunk_failures_release_execution(Context const& context, bool group) {
  auto used = [&] {
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_context_get_device_memory(context.value, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "device memory info");
    return info.used_bytes;
  };
  auto producer = producer_of(context, kBounds);
  Prepared prepared{context, producer.tables.front(), group};
  auto const baseline = used();
  for (auto const replay : {CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY, CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE}) {
    for (auto const status : {CUGEO_GEOMETRY_CUDF_IO_ERROR, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED}) {
      producer.next = 1;
      producer.next_status = status;
      auto const stream = stream_of(producer, replay);
      std::string message;
      CHECK(prepared.execute_streamed(stream, message) == status, "producer failure retains status");
      CHECK(used() == baseline, "producer failure releases execution allocations");
    }
    producer.next_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
    producer.next = producer.tables.size();
    auto const stream = stream_of(producer, replay);
    std::string message;
    CHECK(prepared.execute_streamed(stream, message) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "early EOF fails");
    CHECK(used() == baseline, "early EOF releases execution allocations");
    producer.next = 1;
    CHECK(prepared.execute_streamed(stream, message) == CUGEO_GEOMETRY_CUDF_SUCCESS, "failure recovery returns full rows");
    CHECK(used() == baseline, "recovery releases execution allocations");
  }
  release(producer);
}

void every_read_validates_each_chunk(Context const& context) {
  auto producer = producer_of(context, kBounds);
  auto* const original = producer.tables[1];
  // The empty second chunk lacks only the COUNT Read's required field.
  TableImport missing(context, 0);
  missing.fixed<std::int64_t>(trip::kId, "id", sb::int64(false), {});
  missing.fixed<double>(trip::kTip, "tip", sb::float64(true), {});
  producer.tables[1] = missing.import(sb::kTrip, sb::kTripRows);
  {
    Prepared prepared{context, producer.tables.front(), true};
    for (auto const replay : {CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY, CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE}) {
      producer.next = 1;
      auto const stream = stream_of(producer, replay);
      std::string message;
      CHECK(prepared.execute_streamed(stream, message) == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
            "every Read's required fields bind even on an empty chunk");
    }
  }
  cugeo_geometry_cudf_table_release(producer.tables[1]);
  producer.tables[1] = original;
  {
    Prepared prepared{context, producer.tables.front(), true};
    producer.next = 1;
    auto const stream = stream_of(producer, CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE);
    std::string message;
    CHECK(prepared.execute_streamed(stream, message) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "restored required field returns full rows");
  }
  release(producer);
}

void replay_declaration_is_validated(Context const& context, Producer& producer, bool group) {
  Prepared prepared{context, producer.tables.front(), group};
  struct Case {
    std::uint32_t replay;
    bool with_rewind;
    std::uint32_t reserved0;
    cugeo_geometry_cudf_status status;
    char const* message;
  };
  Case const cases[] = {
      {0, false, 0, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "streamed input replay"},
      {3, true, 0, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "streamed input replay"},
      {CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY, true, 0, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
       "streamed input replay"},
      {CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE, false, 0, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
       "streamed input replay"},
      {CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE, true, 1, CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
       "streamed input reserved"},
  };
  for (auto const& item : cases) {
    producer.next = 1;
    producer.pulls = 0;
    auto stream = stream_of(producer, CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE);
    stream.replay = item.replay;
    stream.rewind = item.with_rewind ? producer_rewind : nullptr;
    stream.reserved0 = item.reserved0;
    std::string message;
    auto const status = prepared.execute_streamed(stream, message);
    if (status != item.status || message != item.message) {
      std::cerr << "status " << status << " message: " << message << '\n';
    }
    CHECK(status == item.status && message == item.message, "replay declaration");
    CHECK(producer.pulls == 0, "no chunk is pulled before the header is valid");
  }
  // Both valid declarations execute the program over every chunk.
  for (auto const replay : {CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY, CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE}) {
    producer.next = 1;
    auto const stream = stream_of(producer, static_cast<std::uint32_t>(replay));
    std::string message;
    auto const status = prepared.execute_streamed(stream, message);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::cerr << message << '\n';
    CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS, "valid replay declaration executes");
  }
  std::cout << "replay declaration: 5 invalid headers refused, 2 valid execute\n";
}

}

int main() {
  // Support helpers this test does not need (the header defines them static).
  (void)&import_zone;
  (void)&wkb_point_ordinate;
  cuda_check(cuInit(0));
  Context context;
  Producer producer;
  append_chunks(producer, kBounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  for (bool const group : {false, true}) {
    rewindable_stream_replays_the_same_chunks(context, producer, group);
    forward_only_stream_is_not_rewindable(context, producer, group);
    rewind_failures_fail_the_feed(context, producer, group);
    replay_declaration_is_validated(context, producer, group);
    rewound_boundaries_are_verified(context, group);
    chunk_failures_release_execution(context, group);
  }
  every_read_validates_each_chunk(context);
  for (auto* table : producer.tables) cugeo_geometry_cudf_table_release(table);
  std::cout << "chunk stream rewind: PASS\n";
}
