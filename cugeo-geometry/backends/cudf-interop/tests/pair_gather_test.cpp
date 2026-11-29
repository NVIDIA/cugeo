// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the page advance, pair borrow, pair gather and column declaration
// contracts of cudf-interop over a real SDK Point Within Polygon pair cursor
// and libcudf tables: full output rows with payload columns, duplicates, NULL
// payloads, a column projected twice, page capacities 1, 3 and whole, pages
// halved after capacity refusals, device budgets, and producer-to-consumer
// stream ordering.
// Does not own: the predicate's semantics; the oracle is a host brute force
// of strict interior containment in axis-aligned boxes over the inputs.
#include "test_support.hpp"
#include <cugeo/geometry/cudf_interop/interop/columns.hpp>
#include <cugeo/geometry/cudf_interop/interop/pairs.hpp>
#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>
#include <cugeo/geometry/cudf_interop/runtime/identity.hpp>
#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>
#include <cugeo/geometry/cudf_interop/runtime/resource.hpp>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <tuple>

namespace {
namespace interop = cugeo::geometry::cudf_interop;
using namespace interop_test;
using cugeo::geometry::cuda::descriptor;

struct Box { double xmin, ymin, xmax, ymax; };
const double kNan = std::numeric_limits<double>::quiet_NaN();
// Points: id (nullable INT64), label (STRING). NULL geometry rows have
// std::nullopt coordinates; an EMPTY Point has NaN coordinates.
struct PointRow { std::optional<std::pair<double, double>> at; std::optional<int64_t> id; std::string label; };
const std::vector<PointRow> kPoints{
    {{{1, 1}}, 10, "a"},
    {{{3, 3}}, 11, "b"},
    {{{4, 1}}, 12, "edge"},       // on the boundary of boxes 0 and 3: not within
    {{{5, 5}}, std::nullopt, "d"},
    {std::nullopt, 14, "null"},
    {{{3, 3}}, 11, "b"},          // a duplicate of row 1
    {{{kNan, kNan}}, 16, "empty"},
    {{{10, 10}}, 17, "outside"},
};
// Regions: name (nullable STRING), weight (INT32). Row 3 duplicates row 0.
struct RegionRow { std::optional<Box> box; bool empty; std::optional<std::string> name; int32_t weight; };
const std::vector<RegionRow> kRegions{
    {Box{0, 0, 4, 4}, false, "west", 1},
    {Box{2, 2, 6, 6}, false, std::nullopt, 2},
    {std::nullopt, false, "null", 3},
    {Box{0, 0, 4, 4}, false, "west again", 4},
    {std::nullopt, true, "empty", 5},
};
using Row = std::tuple<std::optional<int64_t>, std::optional<std::string>, std::optional<std::string>,
                       std::optional<int32_t>, std::optional<int64_t>>;
// Projections: point id, region name, point label, region weight, point id.
const std::vector<interop::pair_projection> kProjections{{0, 1}, {1, 1}, {0, 2}, {1, 2}, {0, 1}};

std::vector<Row> oracle() {
  std::vector<Row> rows;
  for (const auto& p : kPoints) {
    if (!p.at || std::isnan(p.at->first)) continue;
    for (const auto& r : kRegions) {
      if (!r.box) continue;
      const auto [x, y] = *p.at;
      if (r.box->xmin < x && x < r.box->xmax && r.box->ymin < y && y < r.box->ymax)
        rows.emplace_back(p.id, r.name, p.label, r.weight, p.id);
    }
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}

std::unique_ptr<::cudf::column> strings_column(const std::vector<std::optional<std::string>>& rows,
                                             cudaStream_t stream) {
  std::vector<std::string> bytes_rows;
  std::vector<bool> valid;
  for (const auto& row : rows) { bytes_rows.push_back(row.value_or("")); valid.push_back(row.has_value()); }
  return bytes(bytes_rows, valid, false, stream);
}
// Tables in declaration order: geometry WKB, then the payload columns.
std::unique_ptr<::cudf::table> point_table(cudaStream_t stream) {
  std::vector<std::string> wkb; std::vector<bool> valid; std::vector<int64_t> ids; std::vector<bool> id_valid;
  std::vector<std::optional<std::string>> labels;
  for (const auto& p : kPoints) {
    wkb.push_back(p.at ? point(p.at->first, p.at->second) : std::string{"never read"});
    valid.push_back(p.at.has_value());
    ids.push_back(p.id.value_or(-1)); id_valid.push_back(p.id.has_value());
    labels.push_back(p.label);
  }
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(bytes(wkb, valid, false, stream));
  columns.push_back(upload_numeric(ids, ::cudf::data_type{::cudf::type_id::INT64}, stream));
  columns.back()->set_null_mask(upload_bitmap(id_valid, stream), null_count(id_valid));
  columns.push_back(strings_column(labels, stream));
  return std::make_unique<::cudf::table>(std::move(columns));
}
std::unique_ptr<::cudf::table> region_table(cudaStream_t stream) {
  std::vector<std::string> wkb; std::vector<bool> valid; std::vector<int32_t> weights;
  std::vector<std::optional<std::string>> names;
  for (const auto& r : kRegions) {
    wkb.push_back(r.box ? box(r.box->xmin, r.box->ymin, r.box->xmax, r.box->ymax)
                        : r.empty ? polygon({}) : std::string{"never read"});
    valid.push_back(r.box.has_value() || r.empty);
    weights.push_back(r.weight); names.push_back(r.name);
  }
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(bytes(wkb, valid, false, stream));
  columns.push_back(strings_column(names, stream));
  columns.push_back(upload_numeric(weights, ::cudf::data_type{::cudf::type_id::INT32}, stream));
  return std::make_unique<::cudf::table>(std::move(columns));
}

cugeo::geometry::cuda::geometry decode(const interop::spatial_session& session, ::cudf::column_view column,
                              interop::wkb_family family, cudaStream_t producer) {
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_geometry* raw = nullptr;
  const auto outcome = interop::decode_wkb(session.get(), session.cuda_context(), session.device(), column, family,
      interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 0), producer, fixture_resource(), &raw, &diagnostic);
  cugeo::geometry::cuda::geometry geometry(raw);
  interop::check(outcome.status, diagnostic, "fixture geometry decode");
  require(!outcome.mismatch && geometry,
          std::string{"fixture geometry decodes: "} + diagnostic.message);
  return geometry;
}

// One prepared Point Within Polygon join over the fixture tables: a session
// whose output page holds page_rows pairs, the tables, and a pair cursor.
struct Join {
  rmm::cuda_stream producer, consumer;
  std::unique_ptr<interop::spatial_session> session;
  std::unique_ptr<::cudf::table> point_payload, region_payload;
  cugeo::geometry::cuda::geometry points, regions;
  cugeo::geometry::cuda::index index;
  cugeo::geometry::cuda::pair_cursor cursor;

  explicit Join(uint64_t page_rows, uint64_t device_bytes = 64ull << 20) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    interop::check(interop::spatial_session::open(options(device_bytes, 8ull << 20, page_rows),
                interop::describe_resource(rmm::mr::cuda_memory_resource{}, producer.value()), &session,
                &diagnostic), diagnostic, "session");
    auto point_rows = point_table(producer.value());
    auto region_rows = region_table(producer.value());
    points = decode(*session, point_rows->get_column(0).view(), interop::wkb_family::point, producer.value());
    regions = decode(*session, region_rows->get_column(0).view(), interop::wkb_family::polygon, producer.value());
    auto keys = descriptor<cugeo_geometry_cuda_group_keys>();
    keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS; keys.rows = kRegions.size();
    cugeo_geometry_cuda_index* raw_index = nullptr;
    const auto prepared = cugeo_geometry_cuda_index_prepare(session->get(), regions.get(), &keys, &raw_index, nullptr, &diagnostic);
    index.reset(raw_index);
    interop::check(prepared, diagnostic, "index prepares");
    auto region_info = descriptor<cugeo_geometry_cuda_geometry_info>();
    require(cugeo_geometry_cuda_geometry_get_info(session->get(), regions.get(), &region_info, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
            "region info");
    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_WITHIN; request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS; request.left_count = kPoints.size();
    request.expected_region_identity = region_info.identity;
    request.expected_key_version_hi = region_info.identity.hi;
    request.expected_key_version_lo = region_info.identity.lo;
    cugeo_geometry_cuda_pair_cursor* raw_cursor = nullptr;
    const auto created = cugeo_geometry_cuda_pair_cursor_create(session->get(), points.get(), index.get(), &request, &raw_cursor,
                                                  nullptr, &diagnostic);
    cursor.reset(raw_cursor);
    interop::check(created, diagnostic, "cursor creates");
    // Payload copies made on producer and read on consumer: only wait_for
    // orders the gather after them.
    point_payload = std::make_unique<::cudf::table>(point_rows->view(), producer.value(), fixture_resource());
    region_payload = std::make_unique<::cudf::table>(region_rows->view(), producer.value(), fixture_resource());
    interop::wait_for(consumer.value(), producer.value());
  }

  // Drains the cursor with next_pair_page from capacity, borrowing each page
  // with borrow_pairs and gathering it; returns the gathered rows.
  // inject_capacity refuses the first `injected` attempts.
  std::vector<Row> drain(uint64_t& capacity, unsigned injected = 0) {
    const std::array<::cudf::table_view, 2> tables{point_payload->view(), region_payload->view()};
    auto inject = [](void* state) noexcept {
      auto& remaining = *static_cast<unsigned*>(state);
      return remaining > 0 && remaining-- > 0;
    };
    std::vector<Row> rows;
    for (size_t page = 0;; ++page) {
      require(page <= 64, "the cursor finishes");
      auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
      cugeo_geometry_cuda_result* raw_result = nullptr;
      const auto before = capacity;
      const auto status = interop::next_pair_page(cursor.get(), capacity, &raw_result, nullptr, diagnostic,
                                                  "fixture page", inject, &injected);
      cugeo::geometry::cuda::result result(raw_result);
      interop::check(status, diagnostic, "next page");
      require(bool(result), "a successful page has a result");
      require(capacity <= before, "a page capacity only shrinks");
      auto pairs = descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
      auto lease = interop::make_device_lease_owner(interop::retained_device_leases().quarantine());
      require(interop::borrow_pairs(lease, result.get(), consumer.value(), &pairs,
                                    {std::nullopt, session->cuda_context(), session->device()}, "borrow pair rows") ==
                  interop::pair_view_fault::none, "borrow pair rows");
      require(pairs.length <= capacity, "a page holds at most its capacity");
      auto gathered = interop::gather_pairs(tables, pairs, kProjections, consumer.value(), fixture_resource());
      result.reset();
      lease.release("pair lease finishes");
      require(gathered->num_columns() == int(kProjections.size()) && gathered->num_rows() == int(pairs.length),
              "one output column per projection and one row per pair");
      const auto view = gathered->view();
      const auto id = values<int64_t>(view.column(0), consumer.value());
      const auto name = strings(view.column(1), consumer.value());
      const auto label = strings(view.column(2), consumer.value());
      const auto weight = values<int32_t>(view.column(3), consumer.value());
      const auto again = values<int64_t>(view.column(4), consumer.value());
      for (size_t i = 0; i < id.size(); ++i) rows.emplace_back(id[i], name[i], label[i], weight[i], again[i]);
      auto progress = descriptor<cugeo_geometry_cuda_pair_cursor_info>();
      require(cugeo_geometry_cuda_pair_cursor_get_info(cursor.get(), &progress, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS, "cursor info");
      if (progress.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
    }
    std::sort(rows.begin(), rows.end());
    return rows;
  }
};

void join_rows_by_page_capacity() {
  const auto expected = oracle();
  require(!expected.empty(), "fixture: the inputs define matching pairs");
  for (uint64_t page : {1ull, 3ull, 64ull}) {
    Join join(page);
    auto capacity = page;
    require(join.drain(capacity) == expected,
            "page capacity " + std::to_string(page) + ": gathered rows equal the oracle bag");
    require(capacity == page, "a page that fits is not halved");
  }
}

void join_rows_by_device_budget() {
  const auto expected = oracle();
  require(!expected.empty(), "fixture: the inputs define matching pairs");
  bool admitted = false, refused = false;
  for (uint64_t budget : {1ull, 1ull << 10, 1ull << 14, 1ull << 16, 1ull << 18,
                          1ull << 20, 8ull << 20, 64ull << 20}) {
    const auto context = "device budget " + std::to_string(budget);
    try {
      Join join(64, budget);
      uint64_t capacity = 64;
      require(join.drain(capacity) == expected, context + ": gathered rows equal the oracle bag");
      admitted = true;
      std::cout << context << ": " << expected.size() << " oracle rows matched\n";
    } catch (const interop::error& raised) {
      require(raised.sdk_status() == CUGEO_GEOMETRY_CUDA_CAPACITY && raised.kind() == interop::failure::resource_limit,
              context + ": a budget refusal is a typed resource limit");
      refused = true;
      std::cout << context << ": typed resource refusal\n";
    }
  }
  require(admitted, "the device budget sweep compares at least one admitted bag");
  require(refused, "the device budget sweep reaches resource refusal");
}

// The SDK refuses a page above the session's output rows with CUGEO_GEOMETRY_CUDA_CAPACITY
// before any work (cugeo/geometry/cuda/api.h, cursor next): next_pair_page halves
// 64 to 32, 16, 8, 4 and 2, the first that fits 3 rows.
void capacity_refusal_halves_the_page() {
  Join join(3);
  uint64_t capacity = 64;
  require(join.drain(capacity) == oracle(), "rows after halving equal the oracle bag");
  require(capacity == 2, "the page capacity is the first half that fits");
}

void injected_refusals_halve_against_the_real_cursor() {
  Join join(64);
  uint64_t capacity = 64;
  require(join.drain(capacity, 3) == oracle(), "rows after injected refusals equal the oracle bag");
  require(capacity == 8, "three refusals halve 64 three times");
}

// A refusal that finds the cursor in a state other than ACTIVE is not
// retried: it raises CUGEO_GEOMETRY_CUDA_CAPACITY, a resource limit. A drained cursor is
// DONE.
void refusal_on_a_finished_cursor_raises_resource_limit() {
  Join join(64);
  uint64_t capacity = 64;
  require(join.drain(capacity) == oracle(), "the cursor drains");
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  auto always = [](void*) noexcept { return true; };
  cugeo_geometry_cuda_result* raw = nullptr;
  try {
    (void)interop::next_pair_page(join.cursor.get(), capacity, &raw, nullptr, diagnostic, "finished page", always,
                                  nullptr);
  } catch (const interop::error& raised) {
    require(raised.sdk_status() == CUGEO_GEOMETRY_CUDA_CAPACITY && raised.kind() == interop::failure::resource_limit,
            "a terminal refusal is a resource limit");
    require(raw == nullptr && capacity == 64, "nothing is published and the capacity is not halved");
    return;
  }
  require(false, "a refusal on a finished cursor raises");
}

// Halving tries every capacity down to one row: refusals at 4, 2 and 1
// return the last one's CUGEO_GEOMETRY_CUDA_CAPACITY at capacity 1.
void halving_tries_one_row() {
  Join join(64);
  uint64_t capacity = 4;
  unsigned attempts = 0;
  auto refuse = [](void* state) noexcept { return ++*static_cast<unsigned*>(state) > 0; };
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_result* raw = nullptr;
  require(interop::next_pair_page(join.cursor.get(), capacity, &raw, nullptr, diagnostic, "page", refuse, &attempts) ==
              CUGEO_GEOMETRY_CUDA_CAPACITY, "every capacity is refused");
  require(raw == nullptr && capacity == 1 && attempts == 3, "capacities 4, 2 and 1 are each tried once");
}

// A last refusal at capacity 1 is returned, not raised.
void refusal_at_one_row_is_returned() {
  Join join(64);
  uint64_t capacity = 1;
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_result* raw = nullptr;
  auto always = [](void*) noexcept { return true; };
  require(interop::next_pair_page(join.cursor.get(), capacity, &raw, nullptr, diagnostic, "page", always, nullptr) ==
              CUGEO_GEOMETRY_CUDA_CAPACITY && raw == nullptr && capacity == 1, "CUGEO_GEOMETRY_CUDA_CAPACITY at one row is the caller's");
}

void borrow_pairs_checks_its_view() {
  using interop::pair_view_fault;
  Join join(64);
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_result* raw = nullptr;
  uint64_t capacity = 64;
  require(interop::next_pair_page(join.cursor.get(), capacity, &raw, nullptr, diagnostic, "page") == CUGEO_GEOMETRY_CUDA_SUCCESS,
          "a page");
  cugeo::geometry::cuda::result result(raw);
  auto info = descriptor<cugeo_geometry_cuda_result_info>();
  require(cugeo_geometry_cuda_result_get_info(result.get(), &info, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS, "page info");
  const auto context = join.session->cuda_context();
  const auto device = join.session->device();
  auto pairs = descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
  const auto borrow = [&](const interop::pair_view_expectation& expected, bool release) {
    auto lease = interop::make_device_lease_owner(interop::retained_device_leases().quarantine());
    const auto fault = interop::borrow_pairs(lease, result.get(), join.consumer.value(), &pairs, expected, "borrow");
    require(bool(lease), "the borrowed lease is held whether or not the view is accepted");
    if (release) lease.release("the lease retires");
    return fault;
  };
  require(borrow({info.length, context, device}, true) == pair_view_fault::none, "the page's own view is accepted");
  require(pairs.length == info.length, "the view carries the page's length");
  require(borrow({std::nullopt, context, device + 1}, true) == pair_view_fault::device,
          "a view on another device is a fault");
  require(borrow({info.length + 1, context, device}, true) == pair_view_fault::length,
          "a view of another length is a fault");
  require(borrow({std::nullopt, reinterpret_cast<CUcontext>(std::uintptr_t{8}), device}, true) ==
              pair_view_fault::context, "a view on another CUDA context is a fault");
  require(borrow({}, true) == pair_view_fault::none, "an expectation that sets nothing checks only the view");

  auto held = interop::make_device_lease_owner(interop::retained_device_leases().quarantine());
  require(interop::borrow_pairs(held, result.get(), join.consumer.value(), &pairs, {}, "borrow") ==
              pair_view_fault::none, "borrow");
  bool refused = false;
  try {
    (void)interop::borrow_pairs(held, result.get(), join.consumer.value(), &pairs, {}, "borrow");
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  require(refused, "a lease that holds a lease is refused");
  held.release("the first lease retires");
}

void column_declarations() {
  rmm::cuda_stream stream;
  auto points = point_table(stream.value());
  const ::cudf::data_type bytes_type{::cudf::type_id::STRING}, id_type{::cudf::type_id::INT64};
  const std::vector<interop::column_declaration> declared{{bytes_type, true}, {id_type, true}, {bytes_type, false}};
  auto check = [&](::cudf::table_view table, const std::vector<interop::column_declaration>& declarations) {
    return interop::find_column_mismatch(table, declarations, stream.value(), fixture_resource());
  };
  require(!check(points->view(), declared), "a table matching its declarations has no mismatch");
  auto mismatch = check(points->view(), {declared[0], declared[1]});
  require(mismatch && mismatch->kind == interop::column_mismatch::reason::count && mismatch->column == 2,
          "two declarations for three columns is a count mismatch");
  mismatch = check(points->view(), {declared[0], {::cudf::data_type{::cudf::type_id::INT32}, true}, declared[2]});
  require(mismatch && mismatch->kind == interop::column_mismatch::reason::type && mismatch->column == 1,
          "INT64 data under an INT32 declaration is a type mismatch in column 1");
  mismatch = check(points->view(), {declared[0], {id_type, false}, declared[2]});
  require(mismatch && mismatch->kind == interop::column_mismatch::reason::null && mismatch->column == 1,
          "a NULL id under a non-nullable declaration is a null mismatch in column 1");
  // Point row 3 holds the only NULL id; slices around it see no NULL.
  const std::vector<interop::column_declaration> strict{declared[0], {id_type, false}, declared[2]};
  for (auto bounds : {std::vector<::cudf::size_type>{0, 3}, std::vector<::cudf::size_type>{4, 8}}) {
    auto slice = ::cudf::slice(points->view(), bounds)[0];
    require(!check(slice, strict), "NULLs outside a slice are not a mismatch");
  }
  auto slice = ::cudf::slice(points->view(), {2, 5})[0];
  mismatch = check(slice, strict);
  require(mismatch && mismatch->kind == interop::column_mismatch::reason::null && mismatch->column == 1,
          "a NULL inside a slice is a null mismatch");
}
} // namespace

int main() {
  try {
    init_device();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  const std::vector<std::pair<const char*, std::function<void()>>> cases{
      {"join_rows_by_page_capacity", join_rows_by_page_capacity},
      {"join_rows_by_device_budget", join_rows_by_device_budget},
      {"capacity_refusal_halves_the_page", capacity_refusal_halves_the_page},
      {"injected_refusals_halve_against_the_real_cursor", injected_refusals_halve_against_the_real_cursor},
      {"refusal_on_a_finished_cursor_raises_resource_limit", refusal_on_a_finished_cursor_raises_resource_limit},
      {"halving_tries_one_row", halving_tries_one_row},
      {"refusal_at_one_row_is_returned", refusal_at_one_row_is_returned},
      {"borrow_pairs_checks_its_view", borrow_pairs_checks_its_view},
      {"column_declarations", column_declarations},
  };
  return run_cases(cases);
}
