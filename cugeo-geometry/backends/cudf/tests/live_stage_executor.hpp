// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "live_stage_tables.hpp"
#include "stage_executor.hpp"

#include <cstdint>
#include <string_view>

namespace {


// A table the Reads of source `id` bind: `read` names one Read's relation
// ID; 0 binds the table to every Read of the source, one execution input
// each.
struct Input final {
  char const* id{};
  cugeo_geometry_cudf_table* table{};
  std::uint64_t read{};
};

// A contiguous chunking of one streamed input (the first table is the
// descriptor's input table). A rewindable chunking declares
// CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE; its rewind restarts at chunk 0 (or fails
// with rewind_status) and is counted. With replay_tables set, a rewind swaps
// them in: a producer breaking the same-boundaries rewind contract.
struct Chunks final {
  char const* input_id{};
  std::vector<cugeo_geometry_cudf_table*> tables;
  std::vector<std::uint64_t> firsts;
  std::uint64_t total_rows{};
  std::size_t next{1};
  // When set, chunk i >= 1 is produced on demand (one owned reference
  // handed to the stream), and the loader writes its first row.
  std::function<cugeo_geometry_cudf_table*(std::size_t, std::uint64_t*)> loader;
  bool rewindable{};
  std::size_t rewinds{};
  cugeo_geometry_cudf_status rewind_status{CUGEO_GEOMETRY_CUDF_SUCCESS};
  std::vector<cugeo_geometry_cudf_table*> replay_tables;
  std::vector<std::uint64_t> replay_firsts;
  // When nonzero, the first `exhaust_pulls` pulls of chunk `exhaust_chunk`
  // report `exhaust_status` without advancing (counted in `exhausted`), as a
  // read that ran out of device memory (or a decode the cugeo-geometry-cuda child
  // refused past its capacity).
  std::size_t exhaust_chunk{};
  std::size_t exhaust_pulls{};
  std::size_t exhausted{};
  cugeo_geometry_cudf_status exhaust_status{CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED};
  // A producer breaking the contract: its refused pulls advance.
  bool exhaust_advances{};
};

// Appends one chunk per consecutive pair of `bounds` to `stream`, a Chunks or
// another producer with `tables` and `firsts`: `import(first, last)` returns
// the owned table of rows [first, last), whose first row is `first`.
template <class Stream, class Bounds, class Import>
void append_chunks(Stream& stream, Bounds const& bounds, Import&& import) {
  for (std::size_t i = 0; i + 1 < std::size(bounds); ++i) {
    stream.tables.push_back(import(bounds[i], bounds[i + 1]));
    stream.firsts.push_back(bounds[i]);
  }
}

cugeo_geometry_cudf_status next_chunk(void* state, cugeo_geometry_cudf_table** chunk, std::uint64_t* first,
                        cugeo_geometry_cudf_diagnostic* diagnostic) {
  auto* chunks = static_cast<Chunks*>(state);
  if (chunks->next >= chunks->tables.size()) {
    *chunk = nullptr;
    *first = 0;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  if (chunks->exhaust_chunk != 0 && chunks->next == chunks->exhaust_chunk &&
      chunks->exhausted < chunks->exhaust_pulls) {
    ++chunks->exhausted;
    if (chunks->exhaust_advances) ++chunks->next;
    *chunk = nullptr;
    *first = 0;
    std::snprintf(diagnostic->message, sizeof(diagnostic->message), "injected chunk read exhaustion");
    diagnostic->status = chunks->exhaust_status;
    return chunks->exhaust_status;
  }
  if (chunks->loader) {
    *chunk = chunks->loader(chunks->next, first);
    ++chunks->next;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  auto* table = chunks->tables[chunks->next];
  cugeo_geometry_cudf_table_retain(table);
  *chunk = table;
  *first = chunks->firsts[chunks->next];
  ++chunks->next;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status rewind_chunks(void* state, cugeo_geometry_cudf_diagnostic* diagnostic) {
  auto* chunks = static_cast<Chunks*>(state);
  ++chunks->rewinds;
  if (chunks->rewind_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    std::snprintf(diagnostic->message, sizeof(diagnostic->message), "the chunk source is gone");
    diagnostic->status = chunks->rewind_status;
    return chunks->rewind_status;
  }
  chunks->next = 0;
  if (!chunks->replay_tables.empty()) {
    std::swap(chunks->tables, chunks->replay_tables);
    std::swap(chunks->firsts, chunks->replay_firsts);
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

struct Run final {
  cugeo_geometry_cudf_status status{};
  std::string message;
  std::optional<HostResult> result;
  cugeo_geometry_cudf_diagnostic_reason reason{CUGEO_GEOMETRY_CUDF_REASON_NONE};
};

// The relation IDs of the Reads of source `id` in `descriptor`, in
// operation order.
inline std::vector<std::uint64_t> reads_of(cugeo_geometry_cudf_program_desc const& descriptor, char const* id) {
  std::vector<std::uint64_t> found;
  auto const name = std::string_view{id};
  for (std::size_t i = 0; i < descriptor.operation_count; ++i) {
    auto const& operation = descriptor.operations[i];
    if (operation.operation_kind != CUGEO_GEOMETRY_CUDF_OP_READ) continue;
    auto const read_name = std::string_view{
        reinterpret_cast<char const*>(operation.semantic_name.data),
        static_cast<std::size_t>(operation.semantic_name.size)};
    if (read_name != name) continue;
    found.push_back(operation.subject_id);
  }
  CHECK(!found.empty(), "a Read of the input");
  return found;
}

class Executor final {
 public:
  explicit Executor(Context const& context) : context_(context) {}

  // A compiled program and the execute descriptor binding `inputs` (the
  // first chunk's table for the streamed input).
  struct Prepared final {
    Prepared() = default;
    Prepared(Prepared const&) = delete;
    Prepared& operator=(Prepared const&) = delete;
    ~Prepared() {
      if (program != nullptr) cugeo_geometry_cudf_program_release(program);
    }
    cugeo_geometry_cudf_status status{CUGEO_GEOMETRY_CUDF_SUCCESS};
    std::string message;
    cugeo_geometry_cudf_program* program{};
    std::vector<cugeo_geometry_cudf_execution_input> bound;
    std::array<cugeo_geometry_cudf_memory_envelope, 4> envelopes{};
    cugeo_geometry_cudf_execute_desc desc{};
    std::size_t streamed_ordinal{};
    std::size_t partitioned_ordinal{};
  };

  std::unique_ptr<Prepared> prepare(StageProgramBuilder& builder, std::vector<Input> const& inputs,
                                    Chunks* chunks = nullptr, Chunks* partitions = nullptr) {
    auto prepared = std::make_unique<Prepared>();
    builder.set_backend_digest(context_.backend);
    auto descriptor = builder.finish();
    auto diag = diagnostic();
    prepared->status =
        cugeo_geometry_cudf_program_compile_records(context_.value, &descriptor, &prepared->program, &diag);
    prepared->message = diag.message;
    if (prepared->status != CUGEO_GEOMETRY_CUDF_SUCCESS) return prepared;
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_info);
    diag = diagnostic();
    CHECK(cugeo_geometry_cudf_program_get_info(prepared->program, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "program info");
    auto& bound = prepared->bound;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      if (partitions != nullptr && std::strcmp(inputs[i].id, partitions->input_id) == 0) {
        prepared->partitioned_ordinal = bound.size();
      }
      auto input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
      input.input_id = bytes(inputs[i].id);
      input.table = inputs[i].table;
      if (chunks != nullptr && std::strcmp(inputs[i].id, chunks->input_id) == 0) {
        input.table = chunks->tables.front();
        prepared->streamed_ordinal = bound.size();
      }
      auto table_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
      diag = diagnostic();
      CHECK(cugeo_geometry_cudf_table_get_info(input.table, &table_info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
            "table info");
      input.table_version = table_info.table_version;
      input.table_owner = table_info.table_owner;
      auto const reads = inputs[i].read != 0 ? std::vector<std::uint64_t>{inputs[i].read}
                                             : reads_of(descriptor, inputs[i].id);
      for (auto const read : reads) {
        input.read_id = read;
        bound.push_back(input);
      }
    }
    auto& desc = prepared->desc;
    desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execute_desc);
    desc.expected_program_identity = info.program_identity;
    desc.result_version = next_identity();
    desc.result_owner = next_identity();
    desc.result_row_domain_version = next_identity();
    desc.result_row_domain_owner = next_identity();

    desc.result_contract.algorithm = CUGEO_GEOMETRY_CUDF_DIGEST_SHA256;
    desc.result_contract.result_contract = info.result_contract_digest;
    desc.result_contract.physical_program_seal = info.physical_program_seal;
    desc.input_count = bound.size();
    desc.inputs = bound.data();
    desc.parameter_count = parameters.size();
    desc.parameters = parameters.empty() ? nullptr : parameters.data();
    // Every envelope at its context ceiling (input, spatial, relational, export).
    // A test may lower the relational envelope (relational_bytes).
    std::array<std::uint64_t, 4> const ceilings{
        context_.info.input_device_bytes, context_.info.spatial_device_bytes,
        relational_bytes.value_or(context_.info.relational_device_bytes),
        context_.info.export_device_bytes};
    auto& envelopes = prepared->envelopes;
    for (std::size_t i = 0; i < envelopes.size(); ++i) {
      envelopes[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_memory_envelope);
      envelopes[i].domain = static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + i);
      envelopes[i].bytes = ceilings[i];
    }
    desc.envelope_count = envelopes.size();
    desc.envelopes = envelopes.data();
    return prepared;
  }

  // `partitions`: one input supplied in partitions (its `inputs` table is
  // the empty descriptor table; every partition comes from next()).
  Run run(StageProgramBuilder& builder, std::vector<Input> inputs,
          Chunks* chunks = nullptr, Chunks* partitions = nullptr) {
    ++g_executions;
    auto const started = std::chrono::steady_clock::now();
    auto* const coverage = router_coverage::state();
    auto const routed_before =
        coverage != nullptr ? coverage->counter.snapshot() : router_coverage::Counts{};
    auto const prepared = prepare(builder, inputs, chunks, partitions);
    if (prepared->status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      return {prepared->status, prepared->message, std::nullopt};
    }
    auto* const program = prepared->program;
    auto const& desc = prepared->desc;
    auto const streamed_ordinal = prepared->streamed_ordinal;
    auto const partitioned_ordinal = prepared->partitioned_ordinal;
    cugeo_geometry_cudf_status status{};
    auto diag = diagnostic();
    cugeo_geometry_cudf_result* result{};
    namespace runtime = cugeo::geometry::cudf::detail::stage;
    runtime::StageRuntimeTestHooks int64_text_hooks;
    auto* const installed = runtime::stage_runtime_test_hooks();
    if (int64_text_mode()) {
      if (installed == nullptr) runtime::set_stage_runtime_test_hooks(&int64_text_hooks);
      runtime::stage_runtime_test_hooks()->read_int64_text_offsets = true;
    }
    auto partition = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_partition_stream);
    if (partitions != nullptr) {
      partitions->next = 0;
      partitions->rewinds = 0;
      partitions->rewindable = true;
      partition.input_ordinal = partitioned_ordinal;
      partition.total_rows = partitions->total_rows;
      partition.state = partitions;
      partition.next = next_chunk;
      partition.rewind = rewind_chunks;
    }
    if (chunks == nullptr && partitions != nullptr) {
      status = cugeo_geometry_cudf_execute_streamed(context_.value, program, &desc, nullptr, &partition, 1,
                                      &result, &diag);
    } else if (chunks == nullptr) {
      status = cugeo_geometry_cudf_execute(context_.value, program, &desc, &result, &diag);
    } else {
      chunks->next = 1;
      chunks->exhausted = 0;
      chunks->rewinds = 0;
      auto stream = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_chunk_stream);
      stream.replay = chunks->rewindable ? CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE
                                         : CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY;
      if (chunks->rewindable) stream.rewind = rewind_chunks;
      stream.input_ordinal = streamed_ordinal;
      stream.total_rows = chunks->total_rows;
      stream.first_source_row = chunks->firsts.front();
      stream.state = chunks;
      stream.next = next_chunk;
      status = cugeo_geometry_cudf_execute_streamed(context_.value, program, &desc, &stream,
                                      partitions != nullptr ? &partition : nullptr,
                                      partitions != nullptr ? 1 : 0, &result, &diag);
    }
    if (int64_text_mode() && installed == nullptr) runtime::set_stage_runtime_test_hooks(nullptr);
    application_resource::after_call("execute");
    if (after_execute) after_execute();
    CHECK(diag.status == status, "diagnostic status %d vs %d", diag.status, status);
    CHECK((status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (result != nullptr), "result handle");
    Run run{status, diag.message, std::nullopt};
    run.reason = diag.reason;
    if (result != nullptr) {
      run.result = to_host(result);
      cugeo_geometry_cudf_result_release(result);
    }
    if (coverage != nullptr) {
      auto const escaped = router_coverage::record_execution(
          query_path(builder, chunks, partitions), coverage->counter.snapshot() - routed_before);
      CHECK(!escaped.has_value(), "router coverage: %s", escaped->c_str());
    }
    // CUGEO_GEOMETRY_CUDF_TEST_EXECUTION_TIMES=1 prints each execution's wall time.
    static bool const trace = [] {
      auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_TEST_EXECUTION_TIMES");
      return value != nullptr && std::string_view{value} == "1";
    }();
    if (trace) {
      std::printf("[execution %llu] %.1f ms, status %d\n",
                  static_cast<unsigned long long>(g_executions.load()),
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                            started)
                      .count(),
                  status);
      std::fflush(stdout);
    }
    return run;
  }

  // The program's stage implementations and its delivery mode.
  static std::string query_path(StageProgramBuilder const& builder, Chunks const* chunks,
                                Chunks const* partitions) {
    std::string path;
    for (auto const implementation : builder.stage_implementations()) {
      auto const* name = cugeo::geometry::cudf::detail::stage::known_implementation_name(implementation);
      if (!path.empty()) path += ">";
      path += name != nullptr ? name : std::to_string(implementation);
    }
    path += chunks != nullptr ? " streamed" : " resident";
    if (partitions != nullptr) path += " partitioned";
    return path;
  }

  // Overrides the relational envelope of every execution while set.
  std::optional<std::uint64_t> relational_bytes;
  // The parameter values every execution binds (none by default); they stay
  // alive and unchanged while it runs.
  std::vector<cugeo_geometry_cudf_parameter_value> parameters;
  // Called when each execution returns, before its result is read.
  std::function<void()> after_execute;

 private:
  Context const& context_;
};

}
