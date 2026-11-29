// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "program_execution_schema.hpp"
#include "stage_program_builder.hpp"
#include "stage_plan/stage_aggregate.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_fused.hpp"
#include "stage_plan/stage_geometry_output.hpp"
#include "stage_plan/stage_match_state.hpp"
#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_values.hpp"
#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"
#include "cugeo_geometry_cuda_test_support/stream_recorder.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <set>
#include <string_view>
#include <utility>
#include <vector>

namespace stage = cugeo::geometry::cudf::detail::stage;
namespace sb = cugeo::geometry::cudf::test::stage_builder;
using cugeo::geometry::cudf::detail::StatusError;

namespace {

void check(bool condition, char const* what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

cugeo::geometry::cuda::geometry upload_point(cugeo::geometry::cuda::context const& context, double x, double y,
                                    std::uint64_t identity) {
  double coordinates[4]{x, y, 0, 0};
  std::uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
  std::uint8_t dimension = CUGEO_GEOMETRY_CUDA_XY;
  auto d = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  d.kind = CUGEO_GEOMETRY_CUDA_POINT;
  d.rows = d.vertices = 1;
  d.coordinate_stride_bytes = 32;
  d.coordinates_bytes = sizeof(coordinates);
  d.states_bytes = d.dimensions_bytes = 1;
  d.coordinates = coordinates;
  d.states = &state;
  d.dimensions = &dimension;
  d.identity.hi = d.identity.assurance_hi = identity;
  d.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  d.identity.srid = 4326;
  return cugeo::geometry::cuda::upload(context, d);
}

template <typename T>
std::shared_ptr<::cudf::column> device_column(stage::Env& env, ::cudf::type_id type,
                                            std::vector<T> const& values) {
  auto column = ::cudf::make_numeric_column(::cudf::data_type{type},
                                          static_cast<::cudf::size_type>(values.size()),
                                          ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  if (!values.empty()) {
    check(cudaMemcpyAsync(column->mutable_view().head(), values.data(), values.size() * sizeof(T),
                          cudaMemcpyHostToDevice, env.stream.get()) == cudaSuccess,
          "upload a column");
  }
  check(cudaStreamSynchronize(env.stream.get()) == cudaSuccess, "upload a column");
  return std::shared_ptr<::cudf::column>(column.release());
}

std::vector<std::uint64_t> ids_from(std::uint64_t first, std::uint64_t count) {
  std::vector<std::uint64_t> ids(count);
  std::iota(ids.begin(), ids.end(), first);
  return ids;
}

// The rows of `ids` of a relation (d_id INT64, d_geom) whose d_geom is the
// NULL constant `handle` row 0, as the decode admits a malformed record,
// broadcast with the rejection `rejected` names: its entry holds those ids
// (constant_rejections). With `dense`, the ids are a dense range starting
// at ids[0] (a streamed chunk's); without it, row_ids alone (a gathered or
// concatenated frame's).
stage::Frame rejected_frame(stage::Env& env, cugeo_geometry_cuda_geometry* handle,
                            std::vector<std::uint64_t> const& ids,
                            std::vector<std::uint64_t> const& rejected, bool dense) {
  stage::Frame frame;
  frame.rows = static_cast<::cudf::size_type>(ids.size());
  frame.row_ids = device_column(env, ::cudf::type_id::UINT64, ids);
  if (dense) frame.dense_first = ids.front();
  stage::Column key;
  std::vector<std::int64_t> keys(ids.begin(), ids.end());
  key.owned = device_column(env, ::cudf::type_id::INT64, keys);
  key.view = key.owned->view();
  frame.columns.push_back(key);
  stage::Column column;
  column.kind = stage::Column::Kind::kGeometry;
  column.geometry.handle = handle;
  column.geometry.rows = 1;
  column.geometry.kind = CUGEO_GEOMETRY_CUDA_POINT;
  column.geometry.family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
  column.geometry.constant = true;
  column.geometry.null_constant = true;
  column.geometry.constant_row = 0;
  StatusError error(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "invalid WKB row 2: truncated record",
                    CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED);
  error.mark_row_rejection();
  auto rows = std::make_shared<stage::RejectedRows>();
  rows->entries.push_back({device_column(env, ::cudf::type_id::UINT64, rejected), error});
  column.geometry.rejected = std::move(rows);
  frame.columns.push_back(column);
  return frame;
}

// The status `step` raises, or CUGEO_GEOMETRY_CUDF_SUCCESS.
cugeo_geometry_cudf_status raised(std::function<void()> const& step) {
  try {
    step();
  } catch (StatusError const& error) {
    return error.status();
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

std::uint64_t rejected_ids(stage::Frame const& frame) {
  auto const& rejected = frame.columns.at(1).geometry.rejected;
  std::uint64_t total = 0;
  if (rejected != nullptr) {
    for (auto const& entry : rejected->entries) {
      total += static_cast<std::uint64_t>(entry.ids->size());
    }
  }
  return total;
}

stage::Column tag_error(stage::Env& env, stage::Frame const& input) {
  auto const value = ::cudf::get_element(input.columns.at(0).view, 0, env.stream, env.mr);
  auto const tag = static_cast<::cudf::numeric_scalar<std::int64_t> const&>(*value).value(env.stream);
  throw StatusError(tag == 0 ? CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO : CUGEO_GEOMETRY_CUDF_INVALID_WKB,
                      "input-derived witness error");
}

void shared_error_witnesses(stage::Env& env) {
  auto const error = [&](std::int64_t tag) {
    stage::Frame input;
    input.rows = 1;
    stage::Column value;
    value.owned = device_column(env, ::cudf::type_id::INT64, std::vector{tag});
    value.view = value.owned->view();
    input.columns.push_back(std::move(value));
    auto witness = std::make_shared<stage::Frame const>(std::move(input));
    std::weak_ptr<stage::Frame const> observed = witness;
    stage::Column errors;
    errors.errors = device_column(env, ::cudf::type_id::INT64,
        std::vector<std::int64_t>{std::int64_t{1} << stage::kRowErrorNameShift});
    errors.error_list = std::make_shared<std::vector<stage::RowErrorName>>(
        std::initializer_list<stage::RowErrorName>{
          {StatusError(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, "fallback"), std::move(witness), tag_error}});
    return std::pair{std::move(errors), std::move(observed)};
  };
  stage::MatchState state{3, env.stream, env.mr};
  auto [first, first_witness] = error(1);
  auto const first_position = device_column(env, ::cudf::type_id::INT32, std::vector<std::int32_t>{0});
  state.mark_errored(env, first_position->view(), first);
  first = {};
  auto held = state.unresolved_errors(env);
  auto [second, second_witness] = error(0);
  auto const second_position = device_column(env, ::cudf::type_id::INT32, std::vector<std::int32_t>{1});
  state.mark_errored(env, second_position->view(), second);
  second = {};
  state.clear(env.stream);
  check(second_witness.expired(), "a published view retains none of the later state's witnesses");
  check(!first_witness.expired(), "a published view owns its witness after state reset");
  stage::Frame required;
  required.rows = 3;
  required.row_errors = std::move(held.errors);
  required.row_error_list = std::move(held.error_list);
  check(raised([&] { (void)stage::keep_winners(env, std::move(required), false); }) == CUGEO_GEOMETRY_CUDF_INVALID_WKB,
        "a shared witness replays its owned input after state reset");
  check(first_witness.expired(), "the last view releases its witness after consumption");
}

void recursive_error_witnesses(stage::Env& env) {
  constexpr ::cudf::size_type rows = 3, page_rows = 32;
  stage::MatchState state{rows, env.stream, env.mr};
  std::optional<std::int64_t> expected[rows];
  for (std::int32_t page = 0; page < 13; ++page) {
    std::vector<std::int64_t> tags, names;
    for (std::int64_t row = 0; row < page_rows; ++row) {
      tags.push_back(row % 2);
      names.push_back((std::int64_t{1} << stage::kRowErrorNameShift) | row);
    }
    stage::Frame leaf;
    leaf.rows = page_rows;
    stage::Column data;
    data.owned = device_column(env, ::cudf::type_id::INT64, tags);
    data.view = data.owned->view();
    leaf.columns.push_back(data);
    data.errors = device_column(env, ::cudf::type_id::INT64, names);
    data.error_list = std::make_shared<std::vector<stage::RowErrorName>>(
        std::initializer_list<stage::RowErrorName>{
          {StatusError(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, "fallback"),
           std::make_shared<stage::Frame const>(std::move(leaf)), tag_error}});
    stage::Frame parent;
    parent.rows = page_rows;
    parent.columns.push_back(std::move(data));
    auto const row = page % rows;
    auto const position = (page * 6 + row % 2) % page_rows;
    stage::Column error;
    error.errors = device_column(env, ::cudf::type_id::INT64,
        std::vector<std::int64_t>{(std::int64_t{1} << stage::kRowErrorNameShift) | position});
    error.error_list = std::make_shared<std::vector<stage::RowErrorName>>(
        std::initializer_list<stage::RowErrorName>{
          {StatusError(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, "fallback"),
           std::make_shared<stage::Frame const>(std::move(parent)),
           [](stage::Env& env, stage::Frame const& input) {
             return stage::consume_column_errors(env, input.columns.at(0));
           }}});
    auto const at = device_column(env, ::cudf::type_id::INT32, std::vector<std::int32_t>{row});
    state.mark_errored(env, at->view(), error);
    expected[row] = tags[position];
    if (page == 6) {
      auto const settled = device_column(env, ::cudf::type_id::INT32, std::vector<std::int32_t>{2});
      state.mark(settled->view(), env.stream);
    }
    auto retained = state.unresolved_errors(env);
    check(retained.error_list != nullptr, "unsettled input rows retain their errors");
    std::vector<std::shared_ptr<stage::Frame const>> pending;
    for (auto const& name : *retained.error_list) pending.push_back(name.rows);
    std::set<stage::Frame const*> seen;
    std::int64_t held_rows = 0;
    while (!pending.empty()) {
      auto frame = std::move(pending.back());
      pending.pop_back();
      if (frame == nullptr || !seen.insert(frame.get()).second) continue;
      held_rows += frame->rows;
      for (auto const& column : frame->columns) {
        check(column.lazy == nullptr && column.owned != nullptr && column.owned->size() <= frame->rows,
              "compaction releases unselected backing values");
        if (column.error_list != nullptr)
          for (auto const& name : *column.error_list) pending.push_back(name.rows);
      }
    }
    check(held_rows <= 2 * (3 * rows + page_rows + 1),
          "two witness levels respect the state bound plus its largest append");
    stage::Frame required;
    required.rows = rows;
    required.row_errors = std::move(retained.errors);
    required.row_error_list = std::move(retained.error_list);
    auto compacted = required;
    stage::compact_row_errors(env, compacted);
    std::int64_t compacted_rows = 0;
    for (auto const& name : *compacted.row_error_list) {
      compacted_rows += name.rows->rows;
      for (auto const& column : name.rows->columns) if (column.error_list != nullptr)
        for (auto const& nested : *column.error_list) compacted_rows += nested.rows->rows;
    }
    check(compacted_rows <= 2 * rows, "canonical compaction keeps only the named rows at both levels");
    for (::cudf::size_type selected = 0; selected < rows; ++selected) {
      cugeo_geometry_cudf_status const want = (selected == 2 && page >= 6) || !expected[selected].has_value()
          ? CUGEO_GEOMETRY_CUDF_SUCCESS : *expected[selected] == 0 ? CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO : CUGEO_GEOMETRY_CUDF_INVALID_WKB;
      check(raised([&] {
        (void)stage::keep_winners(env, stage::slice_relation(env, required, selected, selected + 1), false);
      }) == want, "nested witness replay follows the selected input position");
    }
    auto empty = stage::slice_relation(env, required, 0, 0);
    stage::compact_row_errors(env, empty);
    check(empty.row_errors == nullptr && empty.row_error_list == nullptr,
          "an empty frame retains no witness");
  }
}

void batched_error_channels(stage::Env& env) {
  auto const named = std::int64_t{1} << stage::kRowErrorNameShift;
  stage::Frame input;
  input.rows = 4;
  std::vector<cugeo_geometry_cudf_status> const statuses{CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, CUGEO_GEOMETRY_CUDF_INVALID_WKB,
                                           CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE};
  for (auto const status : statuses) {
    stage::Column value;
    value.owned = device_column(env, ::cudf::type_id::INT64,
                                 std::vector<std::int64_t>{11, 22, 33, 44});
    value.view = value.owned->view();
    value.errors = device_column(env, ::cudf::type_id::INT64,
                                  std::vector<std::int64_t>{0, named, 0, named});
    value.error_list = std::make_shared<std::vector<stage::RowErrorName>>(
        std::initializer_list<stage::RowErrorName>{{StatusError(status, "scalar witness"),
                                                    nullptr, nullptr}});
    input.columns.push_back(std::move(value));
  }
  input.row_errors = input.columns.back().errors;
  input.row_error_list = input.columns.back().error_list;
  input.columns.pop_back();
  input.columns.push_back(input.columns.front());
  auto zero = input.columns.front();
  zero.errors = device_column(env, ::cudf::type_id::INT64,
                               std::vector<std::int64_t>(input.rows, 0));
  input.columns.push_back(std::move(zero));
  auto const before = cugeo::geometry::cuda::test_support::blocking_host_waits();
  auto const copies_before = cugeo::geometry::cuda::test_support::device_to_host_copies();
  auto kept = stage::carry_geometry(env, input, stage::kNone);
  auto const waits = cugeo::geometry::cuda::test_support::blocking_host_waits() - before;
  auto const copies = cugeo::geometry::cuda::test_support::device_to_host_copies() - copies_before;
  std::cout << "independent column compaction waits " << waits << '\n';
  std::cout << "independent column compaction downloads " << copies.copies
            << " bytes " << copies.bytes << '\n';
  check(waits != 0, "compaction readback observation was reached");
  check(copies.copies != 0, "compaction download observation was reached");
  for (std::size_t column = 0; column < 3; ++column) {
    auto const& value = kept.columns[column];
    check(value.error_list->size() == 1 && value.error_list->front().rows == nullptr &&
              value.error_list->front().error.status() == statuses[column == 2 ? 0 : column],
          "each column retains its independent scalar-error namespace");
    for (::cudf::size_type row = 0; row < input.rows; ++row) {
      auto selected = stage::slice_relation(env, kept, row, row + 1);
      auto const status = raised([&] {
        (void)stage::consume_column_errors(env, selected.columns[column]);
      });
      check(status == (row % 2 == 0 ? CUGEO_GEOMETRY_CUDF_SUCCESS : statuses[column == 2 ? 0 : column]),
            "selected column errors retain their input positions");
    }
  }
  check(kept.row_error_list->front().error.status() == statuses.back(),
        "membership and value namespaces remain independent");
  check(kept.columns.back().errors == nullptr && kept.columns.back().error_list == nullptr,
        "inherited zero marks release their names");
  check(input.columns.back().errors != nullptr && input.columns.front().error_list->size() == 1,
        "compacting a copied frame preserves its emitted consumer");
  // GPU engineering: independent channels share one readback and one upload
  // completion boundary; scalar witnesses require no recursive gathers.
  check(waits <= 2, "independent error columns multiply compaction host waits");
  check(copies.copies <= 1, "independent error columns multiply compaction downloads");
  auto empty = stage::slice_relation(env, kept, 0, 0);
  stage::compact_row_errors(env, empty);
  check(empty.row_errors == nullptr && empty.row_error_list == nullptr,
        "empty membership retains no error");
  for (auto const& column : empty.columns)
    check(column.errors == nullptr && column.error_list == nullptr,
          "empty columns retain no error witness");
}

}

int main() {
  auto options = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
  options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  options.owned_device_bytes = std::uint64_t{64} << 20;
  options.host_output_bytes = std::uint64_t{1} << 20;
  options.output_rows = 1024;
  options.point_tile = 128;
  options.work_per_launch = 128;
  auto context = cugeo::geometry::cuda::create_context(options);
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  CUcontext primary{};
  std::int32_t ordinal{-1};
  cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_cuda_identity(context.get(), &primary, &ordinal, &diagnostic),
                      diagnostic);
  check(cuCtxPushCurrent(primary) == CUDA_SUCCESS, "push the SDK's CUDA context");
  {
    rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
    rmm::mr::cuda_memory_resource resource;
    // SELECT COUNT(ST_GeomFromWKB(d_geom)) FROM damaged.
    sb::StageProgramBuilder builder;
    auto const read = builder.read("damaged", "rows",
                                   {{1, "d_id", sb::int64(false)}, {2, "d_geom", sb::binary(true)}});
    builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    auto const decoded = sb::geom_from_wkb(builder, builder.field_in(read, 2), sb::kPointFamily);
    builder.result(builder.aggregate(read, {}, {{sb::AggKind::COUNT_VALID, decoded, sb::int64(false)}},
                                     {{900, "n", sb::int64(false)}}));
    auto const& program = builder.finish();
    stage::StagePlan plan{program};
    cugeo::geometry::cudf::detail::ProgramExecutionSchema schema{std::pmr::new_delete_resource(), program};
    std::optional<std::size_t> read_relation;
    std::optional<std::size_t> aggregate_relation;
    for (std::size_t r = 0; r < plan.relations().size(); ++r) {
      if (plan.relations()[r].kind == stage::RelKind::kRead) read_relation = r;
      if (plan.relations()[r].kind == stage::RelKind::kAggregate) aggregate_relation = r;
    }
    check(read_relation.has_value() && aggregate_relation.has_value(),
          "the plan holds the Read and the Aggregate");
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
    stage::Env env{plan, schema, stream, rmm::device_async_resource_ref{resource}, {},
                   cugeo::geometry::cudf::detail::RetainedLeases{
                       cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}};
#pragma GCC diagnostic pop
    env.spatial = context.get();
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_cuda_identity(context.get(), &env.cuda_context,
                                                    &env.device_ordinal, &diagnostic),
                        diagnostic);
    auto point = upload_point(context, 0.5, 0.5, 0x2179'0001);
    shared_error_witnesses(env);
    recursive_error_witnesses(env);
    cugeo::geometry::cuda::test_support::sdk_image_anchor.store(
        reinterpret_cast<void const*>(&stage::compact_row_errors));
    batched_error_channels(env);

    // Provider masks can retain all-zero selections. Typed Geometry uses
    // the supplied error for every nonzero byte; Binary preserves WKB
    // record errors (cugeo_geometry_cudf_provider_geometry_sidecar_desc).
    for (auto const wkb_records : {false, true}) {
      std::vector<std::uint64_t> const ids{41, 9, 73, 5};
      for (auto const& marks : {std::vector<std::uint8_t>{0, 0, 0, 0},
                                std::vector<std::uint8_t>{0, 2, CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED,
                                                          CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES}}) {
        auto frame = rejected_frame(env, point.get(), ids, {}, false);
        StatusError const error(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "malformed provider geometry",
                                 CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED);
        auto const rejected = device_column(env, ::cudf::type_id::UINT8, marks);
        stage::RejectionField const fields[]{{rejected->view(), CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS}};
        auto const present = stage::rejection_marks(env, fields);
        auto rows = stage::rejected_rows(env, frame.row_ids->view(), rejected->view(), error,
                                         CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS,
                                         wkb_records, present.front());
        check(rows->entries.empty() == (marks[1] == 0),
              "an all-zero provider mask carries no rejected-row entry");
        for (auto const& entry : rows->entries) {
          check(entry.error.row_rejection() &&
                    entry.error.reason() == CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED,
                "a provider rejection retains its row-error classification and reason");
          if (!wkb_records) {
            check(entry.error.status() == error.status() &&
                      std::string_view(entry.error.what()) == error.what(),
                  "every typed mark retains the supplied error");
          }
        }
        frame.columns.at(1).geometry.rejected = std::move(rows);
        for (::cudf::size_type row = 0; row < frame.rows; ++row) {
          auto const slice = stage::slice_relation(env, frame, row, row + 1);
          auto const mark = marks[static_cast<std::size_t>(row)];
          auto const want = mark == 0 ? CUGEO_GEOMETRY_CUDF_SUCCESS
                            : !wkb_records || mark == 2 ? CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH
                            : mark == CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED ? CUGEO_GEOMETRY_CUDF_INVALID_WKB
                                                              : CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE;
          check(raised([&] {
                  stage::raise_rejected_rows(env, slice, slice.columns.at(1).geometry);
                }) == want,
                "each provider row raises exactly its typed or Binary record error");
        }
        check(raised([&] {
                stage::raise_rejected_rows(env, frame, frame.columns.at(1).geometry);
              }) == (marks[1] == 0 ? CUGEO_GEOMETRY_CUDF_SUCCESS
                       : wkb_records ? CUGEO_GEOMETRY_CUDF_INVALID_WKB : CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH),
              "a Binary record PostGIS rejects decides before other marked records");
      }
    }

    // A slice of one row raises the decode's error exactly on the row the
    // rejection names, through its own ids and a dense range alike, for a
    // geom_from_wkb of it and for a result column of it.
    for (auto const dense : {false, true}) {
      auto const ids = ids_from(10, 4);
      auto const frame = rejected_frame(env, point.get(), ids, {12}, dense);
      for (::cudf::size_type row = 0; row < frame.rows; ++row) {
        auto const slice = stage::slice_relation(env, frame, row, row + 1);
        auto const& geometry = slice.columns.at(1).geometry;
        auto const want = ids[static_cast<std::size_t>(row)] == 12 ? CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH
                                                                   : CUGEO_GEOMETRY_CUDF_SUCCESS;
        check(raised([&] { stage::raise_rejected_rows(env, slice, geometry); }) == want,
              "a slice raises the decode's error on exactly the row the rejection names");
        check(raised([&] {
                (void)stage::geometry_result_rows(env, slice, geometry, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
                                                  0, env.mr);
              }) == want,
              "a result column over a slice raises the decode's error on exactly that row");
      }
    }

    // An aggregate whose group-by of more than one row runs out of device
    // memory folds its input in halves, down to slices of one row each.
    stage::StageRuntimeTestHooks hooks;
    hooks.aggregate_group_rows = 1;
    stage::set_stage_runtime_test_hooks(&hooks);
    {
      stage::AggregateState state{plan, *aggregate_relation};
      auto const frame = rejected_frame(env, point.get(), ids_from(10, 4), {12}, false);
      check(raised([&] { state.accumulate(env, frame); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            "an aggregate folded in halves raises the decode's error on the row it names");
    }
    {
      stage::AggregateState state{plan, *aggregate_relation};
      auto const frame = rejected_frame(env, point.get(), ids_from(10, 4), {99}, true);
      check(raised([&] { state.accumulate(env, frame); }) == CUGEO_GEOMETRY_CUDF_SUCCESS,
            "an aggregate folded in halves raises nothing when the rejection names no row");
      auto const groups = state.finish(env);
      check(groups.rows == 1 && groups.columns.size() == 1, "a keyless aggregate yields one row");
      auto const count = stage::resolved(env, groups.columns.front());
      std::int64_t n = -1;
      check(count.kind == stage::Column::Kind::kValue &&
                cudaMemcpyAsync(&n, count.view.data<std::int64_t>(), sizeof(n),
                                cudaMemcpyDeviceToHost, env.stream.get()) == cudaSuccess &&
                cudaStreamSynchronize(env.stream.get()) == cudaSuccess,
            "read the count");
      check(n == 0, "COUNT of a NULL geometry on every row is 0");
    }
    stage::set_stage_runtime_test_hooks(nullptr);

    // A frame holding a rejection without the ids that align it is an
    // invariant break, reported as one.
    {
      auto frame = rejected_frame(env, point.get(), ids_from(10, 4), {12}, false);
      frame.row_ids = nullptr;
      check(raised([&] {
              stage::raise_rejected_rows(env, frame, frame.columns.at(1).geometry);
            }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
            "rejected rows without their ids are CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE");
    }

    // A TOP_K over streamed chunks crossed with a malformed constant: each
    // chunk's rejection holds every id of the chunk; the breaker keeps a
    // chunk's last `limit` rows, merges them with the winners so far and
    // keeps the last `limit` rows again, as TopKWinners does with its order.
    {
      constexpr std::uint64_t kChunkRows = 64;
      constexpr std::uint64_t kChunks = 8;
      constexpr ::cudf::size_type kLimit = 3;
      auto const last = [&](stage::Frame const& frame) {
        std::vector<std::int32_t> positions(kLimit);
        std::iota(positions.begin(), positions.end(), frame.rows - kLimit);
        auto const map = device_column(env, ::cudf::type_id::INT32, positions);
        return stage::carry_geometry(env, stage::gather_relation(env, frame, map->view()),
                                     *read_relation);
      };
      std::vector<stage::Frame> kept;
      for (std::uint64_t chunk = 0; chunk < kChunks; ++chunk) {
        auto const ids = ids_from(chunk * kChunkRows, kChunkRows);
        kept.push_back(last(rejected_frame(env, point.get(), ids, ids, true)));
        check(rejected_ids(kept.back()) == static_cast<std::uint64_t>(kLimit),
              "a kept chunk's rejection holds only its kept rows' ids");
        if (kept.size() < 2) continue;
        auto winners = last(stage::concatenate(env, kept, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED));
        kept.clear();
        kept.push_back(std::move(winners));
        check(rejected_ids(kept.back()) == static_cast<std::uint64_t>(kLimit),
              "the merged winners' rejection holds only the winners' ids");
        check(raised([&] {
                stage::raise_rejected_rows(env, kept.back(), kept.back().columns.at(1).geometry);
              }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
              "the merged winners still raise the decode's error");
      }
    }
    check(cudaStreamSynchronize(stream.value()) == cudaSuccess, "stream completes");
  }
  CUcontext popped{};
  check(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == primary, "pop the CUDA context");
  std::cout << "live_stage_rejected_constant_test: ok\n";
  return 0;
}
