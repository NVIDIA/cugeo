// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the WKB column contract of cudf-interop over the real SDK and libcudf:
// sliced offsets and validity, NULL and EMPTY rows, Int32 and Int64 offsets,
// declared family and axes, decode options, malformed WKB, WKB and WKT export and the buffers of a
// stream-ordered one, the SDK session over a caller's resource, the
// allocator bridge and device leases across streams.
// Does not own: SDK decode semantics beyond the row states this contract
// relies on, or any engine's mapping of statuses to errors.
// Expected values come from the hand-written WKB inputs.
#include "test_support.hpp"
#include <cugeo_geometry_cudf_interop_test_support/counting_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <cugeo/geometry/cudf_interop/contracts/status_classes.hpp>
#include <cugeo/geometry/cudf_interop/interop/bytes.hpp>
#include <cugeo/geometry/cudf_interop/interop/geometry_export.hpp>
#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>
#include <cugeo/geometry/cudf_interop/runtime/identity.hpp>
#include <cugeo/geometry/cudf_interop/runtime/resource.hpp>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/managed_memory_resource.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <tuple>
#include <utility>

namespace {
namespace interop = cugeo::geometry::cudf_interop;
using namespace interop_test;
using cugeo::geometry::cuda::descriptor;

const interop::session_options kOptions = options(64ull << 20, 8ull << 20, 16);

std::unique_ptr<interop::spatial_session> open(interop::engine_resource resource,
                                               interop::session_options options = kOptions) {
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<interop::spatial_session> session;
  const auto status = interop::spatial_session::open(options, std::move(resource), &session, &diagnostic);
  require(status == CUGEO_GEOMETRY_CUDA_SUCCESS && session, std::string{"session opens: "} + diagnostic.message);
  return session;
}
interop::engine_resource cuda_resource(cudaStream_t stream) {
  return interop::describe_resource(rmm::mr::cuda_memory_resource{}, stream);
}

struct Decoded {
  interop::wkb_decode outcome;
  cugeo::geometry::cuda::geometry geometry;
  std::string message;
};
Decoded decode(const interop::spatial_session& session, ::cudf::column_view column, interop::wkb_family family,
               cudaStream_t producer, interop::wkb_decode_options options = {}) {
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_geometry* raw = reinterpret_cast<cugeo_geometry_cuda_geometry*>(uintptr_t{1});
  Decoded result;
  result.outcome = interop::decode_wkb(session.get(), session.cuda_context(), session.device(), column, family,
      interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 0), producer, fixture_resource(), &raw, &diagnostic,
      options);
  result.message = diagnostic.message;
  const bool published = result.outcome.status == CUGEO_GEOMETRY_CUDA_SUCCESS && !result.outcome.mismatch;
  require(published == (raw != nullptr), "geometry is published exactly when decode succeeds and conforms");
  result.geometry.reset(raw);
  return result;
}
Decoded decode_ok(const interop::spatial_session& session, ::cudf::column_view column, interop::wkb_family family,
                  cudaStream_t producer, interop::wkb_decode_options options = {}) {
  auto result = decode(session, column, family, producer, options);
  require(result.outcome.status == CUGEO_GEOMETRY_CUDA_SUCCESS && !result.outcome.mismatch,
          "decode succeeds: status " + std::to_string(result.outcome.status) + ": " + result.message);
  return result;
}
cugeo_geometry_cuda_geometry_info info(const interop::spatial_session& session, const cugeo::geometry::cuda::geometry& geometry) {
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  auto value = descriptor<cugeo_geometry_cuda_geometry_info>();
  require(cugeo_geometry_cuda_geometry_get_info(session.get(), geometry.get(), &value, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
          "geometry info");
  return value;
}
uint64_t owned_bytes(const interop::spatial_session& session) {
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  auto memory = descriptor<cugeo_geometry_cuda_memory_info>();
  require(cugeo_geometry_cuda_context_get_memory_info(session.get(), &memory, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS, "memory info");
  return memory.owned_device_bytes;
}
// Row states of geometry, read through a device lease on consumer.
std::vector<uint8_t> row_states(const cugeo::geometry::cuda::geometry& geometry, uint64_t rows, cudaStream_t consumer,
                                cugeo::geometry::cuda::geometry* release_before_read = nullptr) {
  auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();
  auto lease = interop::make_device_lease_owner(interop::retained_device_leases().quarantine());
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic* borrow_diagnostic) noexcept {
        return cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry.get(), consumer, &view, output, borrow_diagnostic);
      },
      "borrow row states");
  // The lease, not the caller's handle, keeps the geometry readable.
  if (release_before_read) release_before_read->reset();
  std::vector<uint8_t> states(rows);
  if (rows) check_runtime(cudaMemcpyAsync(states.data(), view.states, rows, cudaMemcpyDeviceToHost, consumer));
  lease.release("lease finishes");
  lease.release("a finished lease releases again as a no-op");
  return states;
}

// A slice that hides one malformed row before it and holds a nonempty Point,
// an EMPTY Point and a NULL row whose bytes are malformed.
void sliced_null_and_empty(bool wide) {
  rmm::cuda_stream producer, consumer;
  auto session = open(cuda_resource(producer.value()));
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  auto column = bytes({"excluded bad WKB", point(2, 3), point(nan, nan), "masked bad WKB"},
                      {true, true, true, false}, wide, producer.value());
  require(::cudf::strings_column_view(column->view()).offsets().type().id() ==
              (wide ? ::cudf::type_id::INT64 : ::cudf::type_id::INT32), "fixture offsets width");
  auto sliced = ::cudf::slice(column->view(), {1, 4})[0];
  auto decoded = decode_ok(*session, sliced, interop::wkb_family::point, producer.value());
  // Decode copies what it keeps: the byte owner may go immediately.
  column.reset();
  const auto geometry_info = info(*session, decoded.geometry);
  require(geometry_info.rows == 3 && geometry_info.kind == CUGEO_GEOMETRY_CUDA_POINT, "the slice's 3 rows decode as Points");
  const auto states = row_states(decoded.geometry, 3, consumer.value(), &decoded.geometry);
  require(states == std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL},
          "row states follow the slice: nonempty, EMPTY, NULL");
  require(owned_bytes(*session) == 0, "geometry and lease retire every owned device byte");
}

// A hand-built STRING view whose offsets child has a nonzero offset decodes
// to the rows the uploaded offsets address.
void child_offset_decode(bool wide) {
  rmm::cuda_stream producer;
  auto session = open(cuda_resource(producer.value()));
  const std::vector<std::string> points{point(2, 3), point(-1.5, 7), point(0, 0), point(9, 8)};
  auto column = with_child_offset(points, {true, true, false, true}, wide, false, 5, producer.value());
  require(column.view.child(0).offset() == 5, "the offsets child is offset by 5");
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto exported_rows = [&](::cudf::column_view view, size_t count) {
    auto decoded = decode_ok(*session, view, interop::wkb_family::point, producer.value());
    std::unique_ptr<::cudf::column> exported;
    require(interop::export_wkb(session->get(), decoded.geometry.get(), count, producer.value(), fixture_resource(),
                                &exported, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS && exported,
            std::string{"export: "} + diagnostic.message);
    return strings(exported->view(), producer.value());
  };
  const auto rows = exported_rows(column.view, points.size());
  for (size_t i = 0; i < points.size(); ++i) {
    if (i == 2) require(!rows[i], "the NULL row exports as NULL");
    else require(rows[i] == points[i], "row " + std::to_string(i) + " exports the uploaded bytes");
  }
  const auto tail = exported_rows(::cudf::slice(column.view, {1, 4})[0], 3);
  require(tail[0] == points[1] && !tail[1] && tail[2] == points[3], "a slice decodes its rows after the child's offset");
}

void declared_family_and_axes() {
  rmm::cuda_stream producer;
  auto session = open(cuda_resource(producer.value()));
  const auto baseline = owned_bytes(*session);
  auto xyz = bytes({point(1, 2), point_z(1, 2, 7)}, {true, true}, false, producer.value());
  auto decoded = decode(*session, xyz->view(), interop::wkb_family::point, producer.value());
  require(decoded.outcome.status == CUGEO_GEOMETRY_CUDA_SUCCESS && decoded.outcome.mismatch,
          "XYZ data under an XY Point declaration is a mismatch");
  auto mixed = bytes({box(0, 0, 1, 1), line({{0, 0}, {1, 1}})}, {true, true}, false, producer.value());
  for (auto family : {interop::wkb_family::polygon, interop::wkb_family::multipolygon})
    require(decode(*session, mixed->view(), family, producer.value()).outcome.mismatch,
            "LineString data under a Polygon or MultiPolygon declaration is a mismatch");
  auto points = bytes({point(1, 2)}, {true}, false, producer.value());
  decoded = decode(*session, points->view(), interop::wkb_family::polygon, producer.value());
  require(decoded.outcome.status != CUGEO_GEOMETRY_CUDA_SUCCESS || decoded.outcome.mismatch,
          "Point data under a Polygon declaration publishes nothing");
  require(owned_bytes(*session) == baseline, "a mismatch keeps no device bytes");
  auto boxes = bytes({box(0, 0, 1, 1)}, {true}, false, producer.value());
  decode_ok(*session, boxes->view(), interop::wkb_family::polygon, producer.value());
  auto regions = bytes({box(0, 0, 1, 1), multipolygon({box(2, 2, 3, 3)})}, {true, true}, false, producer.value());
  decode_ok(*session, regions->view(), interop::wkb_family::multipolygon, producer.value());
  decode_ok(*session, mixed->view(), interop::wkb_family::any, producer.value());
  decode_ok(*session, points->view(), interop::wkb_family::any, producer.value());
  require(decode(*session, xyz->view(), interop::wkb_family::any, producer.value()).outcome.mismatch,
          "an unconstrained family still requires XY axes");
}

void any_family_round_trip() {
  rmm::cuda_stream stream;
  auto session = open(cuda_resource(stream.value()));
  std::string collection(1, '\1');
  u32(collection, 7); u32(collection, 1); collection += point(4, 5);
  const std::vector<std::string> input{point(-0.0, 2), line({}), box(0, 0, 1, 1),
                                       collection, "ignored NULL bytes"};
  auto column = bytes(input, {true, true, true, true, false}, false, stream.value());
  auto decoded = decode_ok(*session, column->view(), interop::wkb_family::any, stream.value());
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<::cudf::column> exported;
  require(interop::export_wkb(session->get(), decoded.geometry.get(), input.size(), stream.value(),
                              fixture_resource(), &exported, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
          "unconstrained-family WKB export");
  const auto actual = strings(exported->view(), stream.value());
  require(actual.size() == input.size(), "unconstrained-family row count");
  for (size_t i = 0; i + 1 < input.size(); ++i)
    require(actual[i] == input[i], "unconstrained-family copied record " + std::to_string(i));
  require(!actual.back(), "unconstrained-family NULL row");
}

// One ring as ISO WKB Polygon Z (type 1003), every vertex at height z.
std::string polygon_z(const std::vector<std::pair<double, double>>& ring, double z) {
  std::string out(1, '\1');
  u32(out, 1003); u32(out, 1); u32(out, uint32_t(ring.size()));
  for (auto [x, y] : ring) { f64(out, x); f64(out, y); f64(out, z); }
  return out;
}
std::string ewkb_polygon(const std::vector<std::pair<double, double>>& ring, uint32_t srid) {
  std::string out(1, '\1');
  u32(out, 0x20000003u); u32(out, srid); u32(out, 1); u32(out, uint32_t(ring.size()));
  for (auto [x, y] : ring) { f64(out, x); f64(out, y); }
  return out;
}

// Under project_xy and explicit_srid, with identity SRID 0, a Z Point, a Z
// Polygon and an EWKB SRID-4326 Polygon decode as their XY records under SRID
// 0, beside a NULL row. Under the default options Z data is a mismatch and the
// EWKB SRID is CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, as before.
void decode_options() {
  rmm::cuda_stream stream;
  auto session = open(cuda_resource(stream.value()));
  const std::vector<std::pair<double, double>> ring{{0, 0}, {2, 0}, {2, 3}, {0, 3}, {0, 0}};
  struct Case {
    const char* name;
    interop::wkb_family family;
    std::string record, xy;
    bool srid;
  };
  const Case cases[]{{"Z Point", interop::wkb_family::point, point_z(1, 2, 3), point(1, 2), false},
                     {"Z Polygon", interop::wkb_family::polygon, polygon_z(ring, 7), polygon({ring}), false},
                     {"EWKB SRID 4326 Polygon", interop::wkb_family::polygon, ewkb_polygon(ring, 4326),
                      polygon({ring}), true}};
  const interop::wkb_decode_options options{.project_xy = true, .explicit_srid = true};
  for (const auto& entry : cases) {
    const std::string name = entry.name;
    auto column = bytes({entry.record, entry.record}, {true, false}, false, stream.value());
    const auto plain = decode(*session, column->view(), entry.family, stream.value());
    if (entry.srid) {
      require(plain.outcome.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, name + ": an EWKB SRID under SRID 0 is CUGEO_GEOMETRY_CUDA_CRS_MISMATCH");
    } else {
      require(plain.outcome.status == CUGEO_GEOMETRY_CUDA_SUCCESS && plain.outcome.mismatch, name + ": Z data is a mismatch");
    }
    auto decoded = decode_ok(*session, column->view(), entry.family, stream.value(), options);
    const auto decoded_info = info(*session, decoded.geometry);
    require(decoded_info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY && decoded_info.identity.srid == 0,
            name + ": decodes as XY under SRID 0");
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::unique_ptr<::cudf::column> exported;
    require(interop::export_wkb(session->get(), decoded.geometry.get(), 2, stream.value(), fixture_resource(),
                                &exported, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS && exported,
            name + ": export: " + diagnostic.message);
    const auto rows = strings(exported->view(), stream.value());
    require(rows[0] == entry.xy && !rows[1], name + ": the row exports its XY record and the NULL row stays NULL");
  }
}

void malformed_then_retry() {
  rmm::cuda_stream producer;
  auto session = open(cuda_resource(producer.value()));
  auto malformed = bytes({point(1, 2), "bad WKB"}, {true, true}, false, producer.value());
  auto decoded = decode(*session, malformed->view(), interop::wkb_family::point, producer.value());
  require(decoded.outcome.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "malformed WKB is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR");
  auto valid = bytes({point(1, 2)}, {true}, false, producer.value());
  decode_ok(*session, valid->view(), interop::wkb_family::point, producer.value());
}

void empty_columns() {
  rmm::cuda_stream producer;
  auto session = open(cuda_resource(producer.value()));
  auto empty = ::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::STRING});
  for (auto family : {interop::wkb_family::any, interop::wkb_family::point, interop::wkb_family::polygon, interop::wkb_family::multipolygon}) {
    auto decoded = decode_ok(*session, empty->view(), family, producer.value());
    require(info(*session, decoded.geometry).rows == 0, "an empty column decodes to 0 rows");
  }
}

void not_bytes_is_invalid_argument() {
  rmm::cuda_stream producer;
  auto session = open(cuda_resource(producer.value()));
  auto numbers = upload_numeric(std::vector<int32_t>{1, 2}, ::cudf::data_type{::cudf::type_id::INT32}, producer.value());
  bool thrown = false;
  try { (void)decode(*session, numbers->view(), interop::wkb_family::point, producer.value()); }
  catch (const std::invalid_argument&) { thrown = true; }
  require(thrown, "a non-STRING column is std::invalid_argument");
}

// The ISO WKB type and ordinates of a Point record.
std::pair<uint32_t, std::pair<double, double>> point_record(const std::string& wkb) {
  require(wkb.size() == 21 && wkb[0] == 1, "a little-endian XY Point record");
  uint32_t type; double x, y;
  std::memcpy(&type, wkb.data() + 1, 4); std::memcpy(&x, wkb.data() + 5, 8); std::memcpy(&y, wkb.data() + 13, 8);
  return {type, {x, y}};
}

void export_round_trip() {
  rmm::cuda_stream stream;
  auto session = open(cuda_resource(stream.value()));
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::string> regions{
      box(0, 0, 4, 4),
      polygon({{{0, 0}, {10, 0}, {10, 10}, {0, 10}, {0, 0}}, {{2, 2}, {2, 4}, {4, 4}, {4, 2}, {2, 2}}}),
      box(9, 9, 9.5, 9.25),
      polygon({}),
      box(0, 0, 4, 4)};
  const std::vector<bool> region_valid{true, true, false, true, true};
  auto column = bytes(regions, region_valid, false, stream.value());
  auto decoded = decode_ok(*session, column->view(), interop::wkb_family::polygon, stream.value());
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<::cudf::column> exported;
  require(interop::export_wkb(session->get(), decoded.geometry.get(), regions.size(), stream.value(),
                              fixture_resource(), &exported, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS && exported,
          std::string{"polygon export: "} + diagnostic.message);
  decoded.geometry.reset();
  require(exported->type().id() == ::cudf::type_id::STRING && exported->size() == ::cudf::size_type(regions.size()),
          "export is one STRING row per geometry row");
  const auto rows = strings(exported->view(), stream.value());
  for (size_t i = 0; i < regions.size(); ++i) {
    if (!region_valid[i]) require(!rows[i], "a NULL row exports as NULL");
    else require(rows[i] == regions[i], "polygon row " + std::to_string(i) + " exports its input WKB");
  }

  const std::vector<std::string> points{point(2, 3), point(-1.5, 1e300), point(nan, nan), point(0, 0)};
  const std::vector<bool> point_valid{true, true, true, false};
  column = bytes(points, point_valid, true, stream.value());
  decoded = decode_ok(*session, column->view(), interop::wkb_family::point, stream.value());
  require(interop::export_wkb(session->get(), decoded.geometry.get(), points.size(), stream.value(),
                              fixture_resource(), &exported, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS && exported,
          std::string{"point export: "} + diagnostic.message);
  const auto point_rows = strings(exported->view(), stream.value());
  require(point_rows[0] == points[0] && point_rows[1] == points[1], "nonempty Points export their input WKB");
  require(point_rows[2].has_value(), "an EMPTY Point exports a value");
  const auto [type, ordinates] = point_record(*point_rows[2]);
  require(type == 1 && std::isnan(ordinates.first) && std::isnan(ordinates.second),
          "an EMPTY Point exports as a Point with NaN ordinates");
  require(!point_rows[3], "a NULL Point exports as NULL");
  require(::cudf::strings_column_view(exported->view()).offsets().type().id() == ::cudf::type_id::INT32,
          "export has Int32 offsets");
}

// Row states of a column's WKB descriptor, from the SDK's row-state scan.
std::vector<uint8_t> described_states(const interop::spatial_session& session, ::cudf::column_view column,
                                      bool binary, cudaStream_t producer, const char* expected_layout) {
  interop::byte_span span;
  require(interop::view_bytes(column, binary, producer, &span) == interop::byte_span_fault::none, "byte span");
  auto desc = descriptor<cugeo_geometry_cuda_cuda_wkb_column_desc>();
  desc.kind = CUGEO_GEOMETRY_CUDA_ANY;
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<::cudf::column> kept;
  require(interop::describe_wkb_column(column, span, producer, fixture_resource(), &desc, &kept, &diagnostic) ==
              CUGEO_GEOMETRY_CUDA_SUCCESS && !kept, std::string{"the column is described: "} + expected_layout);
  desc.identity = interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 0);
  desc.cuda_context = session.cuda_context();
  desc.device_ordinal = session.device();
  desc.producer_stream = producer;
  const auto rows = size_t(column.size());
  rmm::device_buffer states(rows, producer, fixture_resource());
  auto out = descriptor<cugeo_geometry_cuda_cuda_wkb_states_desc>();
  out.row_states = static_cast<uint8_t*>(states.data());
  out.row_states_bytes = rows;
  require(cugeo_geometry_cuda_geometry_wkb_states_device(session.get(), &desc, &out, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
          std::string{"row states: "} + diagnostic.message);
  std::vector<uint8_t> host(rows);
  check_runtime(cudaMemcpyAsync(host.data(), states.data(), rows, cudaMemcpyDeviceToHost, producer));
  check_runtime(cudaStreamSynchronize(producer));
  return host;
}

// The column fields of a WKB descriptor built from a sliced, nullable Int64
// column drive the SDK's row-state scan: nonempty, EMPTY and NULL rows.
void described_column_states() {
  rmm::cuda_stream producer;
  auto session = open(cuda_resource(producer.value()));
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  auto column = bytes({"excluded bad WKB", point(2, 3), point(nan, nan), "masked bad WKB"},
                      {true, true, true, false}, true, producer.value());
  const auto sliced = ::cudf::slice(column->view(), {1, 4})[0];
  interop::byte_span span;
  require(interop::view_bytes(sliced, false, producer.value(), &span) == interop::byte_span_fault::none, "byte span");
  auto desc = descriptor<cugeo_geometry_cuda_cuda_wkb_column_desc>();
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<::cudf::column> kept;
  require(interop::describe_wkb_column(sliced, span, producer.value(), fixture_resource(), &desc, &kept,
                                       &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS && !kept, "the column is described");
  require(desc.rows == 3 && (desc.flags & CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64) && desc.offsets_bytes == 4 * 8 &&
              desc.validity_encoding == CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP && desc.validity_bit_offset == 1 &&
              desc.validity_bytes == 1, "rows, Int64 offsets and the slice's bitmap are described");
  require(described_states(*session, sliced, false, producer.value(), "sliced Int64") ==
              std::vector<uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL}, "row states follow the slice");
}

// Row states of hand-built STRING and binary LIST columns whose offsets child
// has a nonzero offset: the decoys before the child's offset are never read.
void child_offset_states(bool wide, bool list) {
  rmm::cuda_stream producer;
  auto session = open(cuda_resource(producer.value()));
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  auto column = with_child_offset({point(2, 3), point(nan, nan), "masked bad WKB", point(9, 8)},
                                  {true, true, false, true}, wide, list, 5, producer.value());
  require(column.view.child(0).offset() == 5, "the offsets child is offset by 5");
  const std::vector<uint8_t> expected{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY};
  require(described_states(*session, column.view, list, producer.value(), "child offset") == expected,
          "row states follow the uploaded offsets");
  const auto sliced = ::cudf::slice(column.view, {1, 4})[0];
  require(described_states(*session, sliced, list, producer.value(), "child offset slice") ==
              std::vector<uint8_t>(expected.begin() + 1, expected.end()), "a slice adds its offset to the child's");
}

void described_empty_column() {
  rmm::cuda_stream producer;
  auto empty = std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::STRING}, 0, rmm::device_buffer{},
                                              rmm::device_buffer{}, 0);
  auto desc = descriptor<cugeo_geometry_cuda_cuda_wkb_column_desc>();
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<::cudf::column> kept;
  require(interop::describe_wkb_column(empty->view(), interop::byte_span{}, producer.value(), fixture_resource(),
                                       &desc, &kept, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS && kept, "an empty column is described");
  require(desc.rows == 0 && desc.offsets == kept->view().data<int32_t>() && desc.offsets_bytes == 4 &&
              desc.payload == nullptr && desc.validity == nullptr, "one zero offset, no payload, no validity");
  auto rows = bytes({point(1, 2)}, {true}, false, producer.value());
  bool thrown = false;
  try {
    (void)interop::describe_wkb_column(rows->view(), interop::byte_span{}, producer.value(), fixture_resource(), &desc,
                                       &kept, &diagnostic);
  } catch (const std::invalid_argument&) { thrown = true; }
  require(thrown && !kept, "a column with rows needs its byte span: std::invalid_argument");
}

std::vector<std::optional<std::string>> exported_wkb(const interop::geometry_export& exported,
                                                     ::cudf::type_id offsets, cudaStream_t stream) {
  const auto view = interop::export_wkb_view(exported.array(), offsets);
  require(view.type().id() == ::cudf::type_id::STRING && ::cudf::strings_column_view(view).offsets().type().id() == offsets,
          "the view is a STRING column over the export's offsets");
  const ::cudf::column copy(view, stream, fixture_resource());
  return strings(copy.view(), stream);
}

// Encodings, offset widths and row ranges of one geometry export, and the
// zero-copy views over its WKB and bbox arrays.
void geometry_export_views() {
  rmm::cuda_stream stream;
  auto session = open(cuda_resource(stream.value()));
  const std::vector<std::string> regions{box(0, 0, 4, 4), box(1, 1, 3, 2), box(9, 9, 10, 10), box(-2, -3, 5, 6)};
  const std::vector<bool> valid{true, true, false, true};
  auto column = bytes(regions, valid, false, stream.value());
  auto decoded = decode_ok(*session, column->view(), interop::wkb_family::polygon, stream.value());
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  const auto expected = [&](size_t first, size_t count) {
    std::vector<std::optional<std::string>> rows;
    for (size_t i = first; i < first + count; ++i) rows.push_back(valid[i] ? std::optional{regions[i]} : std::nullopt);
    return rows;
  };

  interop::geometry_export exported;
  require(exported.context() == nullptr, "a default export has no context");
  require(exported.run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, 0, 4, 0, 0, {}, &diagnostic) ==
              CUGEO_GEOMETRY_CUDA_SUCCESS, std::string{"export: "} + diagnostic.message);
  require(exported.context() == session->get() && exported.info().rows == 4 && exported.info().null_count == 1,
          "the export reports its context, rows and NULLs");
  uint64_t payload = 0;
  for (size_t i = 0; i < regions.size(); ++i) payload += valid[i] ? regions[i].size() : 0;
  require(exported.info().payload_bytes == payload, "payload_bytes is the bytes of the nonempty rows");
  require(std::string{exported.schema().format} == "Z", "Int64 offsets are Arrow large binary");
  require(exported_wkb(exported, ::cudf::type_id::INT64, stream.value()) == expected(0, 4), "WKB rows with Int64 offsets");

  require(exported.run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS, 1, 2, 0, 0, {}, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS, "range export");
  require(std::string{exported.schema().format} == "z" && exported.array().length == 2, "Int32 offsets, rows 1 and 2");
  require(exported_wkb(exported, ::cudf::type_id::INT32, stream.value()) == expected(1, 2), "the range's WKB rows");

  require(exported.run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, 0, 4, 0, 0, {}, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS, "EWKB export");
  require(exported.run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS, 0, 4, 0, 0, {}, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS, "ORDER_KEY export");
  require(exported.array().length == 4, "one order key per row");

  require(exported.run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BBOX, 0, 0, 4, 0, 0, {}, &diagnostic) ==
              CUGEO_GEOMETRY_CUDA_SUCCESS, "bbox export");
  const auto bbox = interop::export_bbox_view(exported.array());
  require(bbox.type().id() == ::cudf::type_id::STRUCT && bbox.size() == 4 && bbox.num_children() == 4, "four children");
  require(exported.info().bounds[0] == -2 && exported.info().bounds[1] == -3 && exported.info().bounds[2] == 5 &&
              exported.info().bounds[3] == 6, "the export's bounds cover the nonempty rows");
  const std::vector<std::vector<double>> boxes{{0, 0, 4, 4}, {1, 1, 3, 2}, {}, {-2, -3, 5, 6}};
  for (::cudf::size_type k = 0; k < 4; ++k) {
    const auto child = values<double>(bbox.child(k), stream.value());
    for (size_t row = 0; row < boxes.size(); ++row) {
      if (boxes[row].empty()) require(!child[row], "a NULL row has a NULL bbox");
      else require(child[row] == boxes[row][size_t(k)], "bbox ordinate " + std::to_string(k) + " of row " + std::to_string(row));
    }
  }

  require(exported.run(session->get(), decoded.geometry.get(), 99, 0, 0, 4, 0, 0, {}, &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
          "an unknown encoding is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR");
  require(exported.array().release == nullptr && exported.schema().release == nullptr && exported.reset(),
          "a failed export leaves its roots released");
}

// Tier: every merge. Expected EWKB comes from the input WKB and independent
// root-header encoding; no label normalization belongs to this interface.
void effective_srid_export() {
  rmm::cuda_stream stream;
  auto session = open(cuda_resource(stream.value()));
  const std::vector<std::string> input{point(1, 2), point(1, 2), point(5, 6), point(1, 2)};
  const std::vector<bool> valid{true, true, false, true};
  auto column = bytes(input, valid, false, stream.value());
  auto decoded = decode_ok(*session, column->view(), interop::wkb_family::point, stream.value());
  const std::array<int32_t, 4> labels{0, 4326, 123456, INT32_MIN};
  rmm::device_buffer device{labels.data(), sizeof(labels), stream.value(), fixture_resource()};
  rmm::device_buffer outcome{8 * CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS, stream.value(), fixture_resource()};
  check_runtime(cudaStreamSynchronize(stream.value()));
  const std::span<const int32_t> srids{static_cast<const int32_t*>(device.data()), labels.size()};
  std::vector<std::optional<std::string>> expected;
  for (size_t i = 0; i < input.size(); ++i) {
    if (!valid[i]) { expected.push_back(std::nullopt); continue; }
    auto row = input[i];
    if (labels[i]) {
      row[4] = char(uint8_t(row[4]) | 0x20);
      std::string word;
      for (unsigned b = 0; b < 4; ++b) word.push_back(char(uint32_t(labels[i]) >> (8 * b)));
      row.insert(5, word);
    }
    expected.push_back(std::move(row));
  }
  for (const bool ordered : {false, true}) {
    interop::geometry_export exported;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto* words = static_cast<uint64_t*>(outcome.data());
    const auto status = ordered
        ? exported.enqueue_wkb(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, 0, input.size(),
                               reinterpret_cast<CUstream>(stream.value()), words, srids, &diagnostic)
        : exported.run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, 0, input.size(), 0, 0, srids, &diagnostic);
    require(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string{"effective SRID export: "} + diagnostic.message);
    ArrowArray array = exported.array();
    if (ordered) {
      std::array<uint64_t, CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS> host{};
      check_runtime(cudaMemcpyAsync(host.data(), words, sizeof(host), cudaMemcpyDeviceToHost, stream.value()));
      check_runtime(cudaStreamSynchronize(stream.value()));
      require(host[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] == 0, "per-row stream outcome succeeds");
      array.null_count = int64_t(host[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT]);
    }
    const ::cudf::column copy(interop::export_wkb_view(array, ::cudf::type_id::INT64), stream.value(), fixture_resource());
    require(exported.schema().metadata == nullptr && strings(copy.view(), stream.value()) == expected,
            "mixed effective SRIDs preserve bytes, row association and NULL");
    check_runtime(cudaStreamSynchronize(stream.value()));
  }
  interop::geometry_export uniform;
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  require(uniform.run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, 0, input.size(), 0, 0, srids.first(0), &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS, "an empty span retains uniform export");
  for (size_t i = 0; i < input.size(); ++i)
    expected[i] = valid[i] ? std::optional{input[i]} : std::nullopt;
  require(exported_wkb(uniform, ::cudf::type_id::INT64, stream.value()) == expected,
          "an empty span with a nonnull data pointer preserves ISO WKB");
}

// written_wkb describes every buffer a stream-ordered WKB export writes, in
// Arrow order, within the export's allocation and with the bytes the export
// wrote (the payload's from the outcome word): copies of the spans alone
// give the export's rows. Without a stream-ordered export it throws
// std::invalid_argument, and for buffers moved out of order, onto each other
// or outside the allocation std::runtime_error.
void stream_ordered_export_spans() {
  rmm::cuda_stream stream;
  auto session = open(cuda_resource(stream.value()));
  const std::vector<std::string> regions{box(0, 0, 4, 4), box(1, 1, 3, 2), box(9, 9, 10, 10), box(-2, -3, 5, 6),
                                         box(7, 7, 8, 9)};
  const std::vector<bool> valid{true, true, false, true, true};
  auto column = bytes(regions, valid, false, stream.value());
  auto decoded = decode_ok(*session, column->view(), interop::wkb_family::polygon, stream.value());
  std::vector<std::optional<std::string>> expected;
  uint64_t payload = 0;
  for (size_t i = 0; i < regions.size(); ++i) {
    expected.push_back(valid[i] ? std::optional{regions[i]} : std::nullopt);
    payload += valid[i] ? regions[i].size() : 0;
  }
  const uint64_t rows = regions.size();
  rmm::device_buffer outcome{8 * CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS, stream.value(), fixture_resource()};
  auto* const words = static_cast<uint64_t*>(outcome.data());
  for (const bool narrow : {false, true}) {
    const std::string what = narrow ? "Int32 offsets" : "Int64 offsets";
    interop::geometry_export exported;
    bool thrown = false;
    try {
      (void)exported.written_wkb();
    } catch (const std::invalid_argument&) { thrown = true; }
    require(thrown, what + ": an export that holds nothing has no spans: std::invalid_argument");
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    require(exported.enqueue_wkb(session->get(), decoded.geometry.get(),
                                 narrow ? uint32_t(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS) : 0u, 0, rows,
                                 reinterpret_cast<CUstream>(stream.value()), words, {}, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
            what + ": stream-ordered export: " + diagnostic.message);
    const auto written = exported.written_wkb();
    const auto& array = exported.array();
    require(uint64_t(array.n_buffers) == written.buffers.size() &&
                written.failure == words + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE,
            what + ": one span per Arrow buffer, and the outcome's failure word");
    const auto base = reinterpret_cast<uintptr_t>(exported.info().allocation_base);
    for (size_t k = 0; k < written.buffers.size(); ++k) {
      const auto& span = written.buffers[k];
      const auto at = reinterpret_cast<uintptr_t>(span.data);
      require(span.data == array.buffers[k] && at >= base && at + span.bytes <= base + exported.info().allocation_bytes,
              what + ": span " + std::to_string(k) + " is the array's buffer, within the export's allocation");
    }
    std::array<uint64_t, CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS> host{};
    check_runtime(cudaMemcpyAsync(host.data(), words, sizeof(host), cudaMemcpyDeviceToHost, stream.value()));
    check_runtime(cudaStreamSynchronize(stream.value()));
    require(host[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] == 0, what + ": the export succeeds");
    const auto bytes_of = [&](const interop::export_span& span) {
      return span.written ? host[size_t(span.written - words)] : span.bytes;
    };
    require(bytes_of(written.buffers[0]) == ::cudf::bitmask_allocation_size_bytes(::cudf::size_type(rows)) &&
                bytes_of(written.buffers[1]) == (rows + 1) * (narrow ? 4 : 8) && bytes_of(written.buffers[2]) == payload,
            what + ": the spans count libcudf's bitmask allocation, the offsets and the payload bytes written");
    // libcudf reads a validity bitmap in whole padded allocations, so each
    // copy sits in zeroed memory of at least that size.
    std::vector<rmm::device_buffer> copies;
    std::array<const void*, 3> buffers{};
    for (size_t k = 0; k < written.buffers.size(); ++k) {
      const auto& span = written.buffers[k];
      require(bytes_of(span) <= span.bytes, what + ": span " + std::to_string(k) + " writes within its bound");
      auto& copied = copies.emplace_back(
          std::max(size_t(bytes_of(span)), ::cudf::bitmask_allocation_size_bytes(::cudf::size_type(rows))), stream.value(),
          fixture_resource());
      check_runtime(cudaMemsetAsync(copied.data(), 0, copied.size(), stream.value()));
      check_runtime(cudaMemcpyAsync(copied.data(), span.data, bytes_of(span), cudaMemcpyDeviceToDevice, stream.value()));
      buffers[k] = copied.data();
    }
    ArrowArray copy{};
    copy.length = array.length;
    copy.null_count = int64_t(host[CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT]);
    copy.n_buffers = int64_t(buffers.size());
    copy.buffers = buffers.data();
    const ::cudf::column rebuilt(interop::export_wkb_view(copy, narrow ? ::cudf::type_id::INT32 : ::cudf::type_id::INT64),
                               stream.value(), fixture_resource());
    require(strings(rebuilt.view(), stream.value()) == expected, what + ": the copied spans hold the export's rows");
    const auto end = base + exported.info().allocation_bytes;
    const auto validity = reinterpret_cast<uintptr_t>(array.buffers[0]);
    const auto offsets = reinterpret_cast<uintptr_t>(array.buffers[1]);
    const std::vector<std::tuple<std::string, size_t, uintptr_t>> broken{
        {"validity before the allocation", 0, base - 1},
        {"validity after the offsets", 0, offsets + 1},
        {"offsets inside the validity", 1, validity + 1},
        {"offsets running past the allocation", 1, end - 1},
        {"payload past the allocation", 2, end + 1},
    };
    for (const auto& [layout, k, at] : broken) {
      const void* const held = array.buffers[k];
      array.buffers[k] = reinterpret_cast<const void*>(at);
      bool rejected = false;
      try {
        (void)exported.written_wkb();
      } catch (const std::runtime_error&) { rejected = true; }
      array.buffers[k] = held;
      require(rejected, what + ": " + layout + " is std::runtime_error");
    }
  }
}

using cugeo_geometry_cudf_interop_test_support::CountingResource;

// copy_wkb_export narrows an Int64 export to Int32 offsets while its payload
// is at most the bound and keeps Int64 offsets above it, with the same rows;
// a row longer than the row bound, measured by the caller or on the host, is
// refused with no column. A WKT export copies the same way.
void export_offset_width() {
  rmm::cuda_stream stream;
  auto session = open(cuda_resource(stream.value()));
  const std::vector<std::string> regions{box(0, 0, 4, 4), box(1, 1, 3, 2), polygon({}), box(-2, -3, 5, 6)};
  const std::vector<bool> valid{true, false, true, true};
  auto column = bytes(regions, valid, false, stream.value());
  auto decoded = decode_ok(*session, column->view(), interop::wkb_family::polygon, stream.value());
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  auto exported = std::make_shared<interop::geometry_export>();
  interop::stream_retention retention;
  require(exported->run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, 0, regions.size(), 0, 0, {}, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string{"export: "} + diagnostic.message);
  std::vector<std::optional<std::string>> expected;
  for (size_t i = 0; i < regions.size(); ++i) expected.push_back(valid[i] ? std::optional{regions[i]} : std::nullopt);
  const auto copy = [&](std::shared_ptr<const interop::geometry_export> from, interop::wkb_copy_bounds bounds,
                        std::optional<uint64_t> longest) {
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto out = std::make_unique<::cudf::column>();
    const auto status = interop::copy_wkb_export(std::move(from), bounds, longest, stream.value(), fixture_resource(), retention, &out,
                                                 &diagnostic);
    return std::pair{status, std::move(out)};
  };
  const auto payload = exported->info().payload_bytes;
  const std::pair<uint64_t, ::cudf::type_id> widths[]{
      {payload + 1, ::cudf::type_id::INT32}, {payload, ::cudf::type_id::INT32}, {payload - 1, ::cudf::type_id::INT64}};
  for (const auto& [bound, offsets] : widths) {
    const auto label = "payload " + std::to_string(payload) + ", bound " + std::to_string(bound);
    const auto [status, out] = copy(exported, {bound, payload}, std::nullopt);
    require(status == CUGEO_GEOMETRY_CUDA_SUCCESS && out->type().id() == ::cudf::type_id::STRING &&
                out->size() == ::cudf::size_type(regions.size()) && out->null_count() == 1,
            label + ": one STRING row per row, one NULL");
    require(::cudf::strings_column_view(out->view()).offsets().type().id() == offsets, label + ": offsets width");
    require(strings(out->view(), stream.value()) == expected, label + ": the rows are the input WKB");
  }
  const auto [wide_status, wide] = copy(exported, {.row=std::nullopt,.keep_int64=true}, std::nullopt);
  require(wide_status==CUGEO_GEOMETRY_CUDA_SUCCESS &&
              ::cudf::strings_column_view(wide->view()).offsets().type().id()==::cudf::type_id::INT64 &&
              strings(wide->view(),stream.value())==expected,
          "aggregate state keeps Int64 offsets, NULL, EMPTY and member bytes");
  for (const uint64_t bound : {payload - 1, payload}) {
    const auto label = "bound " + std::to_string(bound) + " under a refusing current resource";
    CountingResource denying, chosen;
    denying.counts->refuse.store(true);
    auto chosen_resource = chosen.resource();
    auto previous = rmm::mr::set_current_device_resource(denying.resource());
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::unique_ptr<::cudf::column> out;
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
    std::string thrown;
    try {
      status = interop::copy_wkb_export(exported, {bound, payload}, std::nullopt, stream.value(), chosen_resource,
                                        retention, &out, &diagnostic);
    } catch (const std::exception& error) { thrown = error.what(); }
    rmm::mr::set_current_device_resource(std::move(previous));
    require(thrown.empty() && status == CUGEO_GEOMETRY_CUDA_SUCCESS && out, label + ": the copy succeeds " + thrown);
    const auto width = bound < payload ? sizeof(int64_t) : sizeof(int32_t);
    require(chosen.counts->live.load() ==
                (regions.size() + 1) * width + payload + ::cudf::bitmask_allocation_size_bytes(out->size()),
            label + ": every byte of the column comes from mr");
    require(out->null_count() == 1 && strings(out->view(), stream.value()) == expected,
            label + ": the rows, bytes and mask are the input's");
  }
  const uint64_t longest = regions[0].size();
  for (const auto measured : {std::optional<uint64_t>{}, std::optional{longest}}) {
    const auto label = std::string{measured ? "caller-measured" : "host-measured"} + " longest row";
    const auto [kept_status, kept] = copy(exported, {payload, longest}, measured);
    require(kept_status == CUGEO_GEOMETRY_CUDA_SUCCESS && kept && strings(kept->view(), stream.value()) == expected,
            label + ": a row at the row bound is kept");
    const auto [status, refused] = copy(exported, {payload, longest - 1}, measured);
    require(status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && diagnostic.status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                std::string{diagnostic.message}.find(std::to_string(longest) + " bytes exceeds") != std::string::npos &&
                !refused, label + ": a row one byte over is CUGEO_GEOMETRY_CUDA_UNSUPPORTED with no column");
  }
  for (const interop::wkb_copy_bounds bounds : {interop::wkb_copy_bounds{uint64_t(INT32_MAX) + 1, 1},
                                                interop::wkb_copy_bounds{1, uint64_t(INT32_MAX) + 1}}) {
    bool thrown = false;
    try { (void)copy(exported, bounds, std::nullopt); } catch (const std::invalid_argument&) { thrown = true; }
    require(thrown, "a bound past INT32_MAX is std::invalid_argument");
  }

  bool unbounded_narrow=false;
  try { (void)copy(exported,{.row=std::nullopt},std::nullopt); }
  catch (const std::invalid_argument&) { unbounded_narrow=true; }
  require(unbounded_narrow,"unbounded rows require the private Int64 representation");

  auto narrow = std::make_shared<interop::geometry_export>();
  require(narrow->run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS, 0, regions.size(), 0, 0, {}, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS,
          "Int32 export");
  bool thrown = false;
  try { (void)copy(narrow, {}, std::nullopt); } catch (const std::invalid_argument&) { thrown = true; }
  require(thrown, "an export with Int32 offsets is std::invalid_argument");

  auto text = std::make_shared<interop::geometry_export>();
  require(text->run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT, 0, 0, regions.size(), 0, 3, {}, &diagnostic) == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string{"WKT export: "} + diagnostic.message);
  require(std::string{text->schema().format} == "U", "WKT with Int64 offsets is Arrow large utf8");
  const auto wkt = exported_wkb(*text, ::cudf::type_id::INT64, stream.value());
  require(wkt[0] && wkt[0]->rfind("POLYGON((", 0) == 0 && !wkt[1], "the view holds the WKT rows and the NULL row");
  const auto [text_status, text_copy] = copy(text, {}, std::nullopt);
  require(text_status == CUGEO_GEOMETRY_CUDA_SUCCESS && text_copy->null_count() == 1 &&
              ::cudf::strings_column_view(text_copy->view()).offsets().type().id() == ::cudf::type_id::INT32 &&
              strings(text_copy->view(), stream.value()) == wkt,
          "a WKT export copies as its rows with Int32 offsets");
  require(text->run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, 0, regions.size(), 0, 3, {}, &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
          "decimal digits reach the SDK descriptor, which refuses them outside WKT");

  exported = std::make_shared<interop::geometry_export>();
  require(exported->run(session->get(), decoded.geometry.get(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, 0, 0, 0, 0, {}, &diagnostic) ==
              CUGEO_GEOMETRY_CUDA_SUCCESS, "zero-row export");
  const auto [none_status, none] = copy(exported, {}, std::nullopt);
  require(none_status == CUGEO_GEOMETRY_CUDA_SUCCESS && none->type().id() == ::cudf::type_id::STRING && none->size() == 0,
          "zero rows copy as an empty STRING column");
  const auto [empty_wide_status,empty_wide]=copy(exported,{.keep_int64=true},std::nullopt);
  require(empty_wide_status==CUGEO_GEOMETRY_CUDA_SUCCESS && empty_wide->size()==0 &&
              ::cudf::strings_column_view(empty_wide->view()).offsets().type().id()==::cudf::type_id::INT64,
          "empty aggregate state keeps Int64 offsets");
}

void device_budget_capacity() {
  rmm::cuda_stream producer;
  auto tiny = open(cuda_resource(producer.value()), options(1, 8ull << 20, 16));
  auto valid = bytes({point(1, 2)}, {true}, false, producer.value());
  auto decoded = decode(*tiny, valid->view(), interop::wkb_family::point, producer.value());
  require(decoded.outcome.status == CUGEO_GEOMETRY_CUDA_CAPACITY, "a 1-byte device budget is CUGEO_GEOMETRY_CUDA_CAPACITY");
}

// cugeo_geometry_cuda_device_allocator (cugeo/geometry/cuda/api.h): every SDK device allocation
// goes through the caller's resource, a refusal is CUGEO_GEOMETRY_CUDA_CAPACITY, and the
// allocator is released once after the context, every child and the last
// allocation retire.
void allocator_bridge() {
  rmm::cuda_stream producer, consumer;
  CountingResource counting;
  const auto counts = counting.counts;
  auto session = open(interop::describe_resource(counting.resource(), producer.value()));
  auto valid = bytes({point(1, 2)}, {true}, false, producer.value());
  auto decoded = decode_ok(*session, valid->view(), interop::wkb_family::point, producer.value());
  require(counts->allocations.load() > 0, "SDK device memory comes from the caller's resource");
  require(counts->live.load() == owned_bytes(*session), "every owned SDK device byte is live in the resource");
  counts->refuse.store(true);
  require(decode(*session, valid->view(), interop::wkb_family::point, producer.value()).outcome.status ==
              CUGEO_GEOMETRY_CUDA_CAPACITY, "a refusing resource is CUGEO_GEOMETRY_CUDA_CAPACITY");
  counts->refuse.store(false);
  decode_ok(*session, valid->view(), interop::wkb_family::point, producer.value());
  auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();
  auto lease = interop::make_device_lease_owner(interop::retained_device_leases().quarantine());
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic* borrow_diagnostic) noexcept {
        return cugeo_geometry_cuda_geometry_borrow_row_states_device(decoded.geometry.get(), consumer.value(), &view, output,
                                                       borrow_diagnostic);
      },
      "borrow row states");
  session.reset();
  decoded.geometry.reset();
  counting = CountingResource{};
  require(counts->live.load() > 0, "a leased child keeps its allocations after the session and caller retire");
  uint8_t state = 255;
  check_runtime(cudaMemcpyAsync(&state, view.states, 1, cudaMemcpyDeviceToHost, consumer.value()));
  lease.release("lease finishes");
  require(state == CUGEO_GEOMETRY_CUDA_NONEMPTY, "the leased row state stays readable");
  require(counts.use_count() == 1 && counts->live.load() == 0,
          "the last child's release frees every allocation and releases the allocator");
}

// A row count a cuDF column cannot index is CUGEO_GEOMETRY_CUDA_UNSUPPORTED, a missing
// capability, before the SDK or the caller's resource is asked for anything.
void export_row_bound() {
  rmm::cuda_stream stream;
  CountingResource counting;
  const auto counts = counting.counts;
  auto output_resource = counting.resource();
  auto session = open(interop::describe_resource(counting.resource(), stream.value()));
  auto column = bytes({point(1, 2)}, {true}, false, stream.value());
  auto decoded = decode_ok(*session, column->view(), interop::wkb_family::point, stream.value());
  const auto allocations = counts->allocations.load();
  const uint64_t bound = uint64_t(std::numeric_limits<int32_t>::max());
  for (const uint64_t rows : {bound, bound + 1, std::numeric_limits<uint64_t>::max()}) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto exported = std::make_unique<::cudf::column>();
    const auto status = interop::export_wkb(session->get(), decoded.geometry.get(), rows, stream.value(),
                                            output_resource, &exported, &diagnostic);
    const auto label = std::to_string(rows) + " rows";
    require(status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && diagnostic.status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && diagnostic.message[0] != 0 &&
                !exported, label + ": CUGEO_GEOMETRY_CUDA_UNSUPPORTED with a diagnostic and no column");
    require(interop::classify(status) == interop::failure::missing_capability, label + ": a missing capability");
  }
  require(counts->allocations.load() == allocations, "the refusal allocates nothing");
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<::cudf::column> exported;
  require(interop::export_wkb(session->get(), decoded.geometry.get(), bound - 1, stream.value(), output_resource,
                              &exported, &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !exported,
          "INT32_MAX - 1 rows pass the bound to the SDK, which refuses rows the geometry lacks");
}

void resource_description() {
  rmm::cuda_stream producer;
  auto plain = interop::describe_resource(rmm::mr::cuda_memory_resource{}, producer.value());
  require(!plain.pool && !plain.managed, "cudaMalloc memory has no pool and is not managed");
  auto managed = interop::describe_resource(rmm::mr::managed_memory_resource{}, producer.value());
  require(managed.managed, "managed memory is described as managed");
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<interop::spatial_session> refused;
  require(interop::spatial_session::open(kOptions, std::move(managed), &refused, &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
              !refused, "a managed resource opens no session: CUGEO_GEOMETRY_CUDA_UNSUPPORTED");
  void* handle = nullptr;
  interop::engine_resource pooled;
  {
    rmm::mr::cuda_async_memory_resource async;
    handle = async.pool_handle();
    pooled = interop::describe_resource(async, producer.value());
  }
  require(pooled.pool == handle && !pooled.managed, "an async resource is described by its CUDA memory pool");
  // The test dropped its owner; the described resource keeps the pool alive.
  auto column = std::make_unique<::cudf::column>(bytes({point(1, 2)}, {true}, false, producer.value())->view(),
                                               producer.value(), pooled.resource);
  auto session = open(pooled);
  decode_ok(*session, column->view(), interop::wkb_family::point, producer.value());
}

// session_options reach cugeo_geometry_cuda_context_create as given: the SDK refuses a
// profile it does not execute and zero work sizes (cugeo/geometry/cuda/api.h).
void session_takes_profile_and_tuning() {
  rmm::cuda_stream producer;
  auto attempt = [&](interop::session_options chosen) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::unique_ptr<interop::spatial_session> session;
    const auto status = interop::spatial_session::open(chosen, cuda_resource(producer.value()), &session,
                                                       &diagnostic);
    require((status == CUGEO_GEOMETRY_CUDA_SUCCESS) == bool(session), "a session is published exactly on success");
    return status;
  };
  auto chosen = kOptions;
  require(attempt(chosen) == CUGEO_GEOMETRY_CUDA_SUCCESS, "the PostGIS profile with nonzero sizes opens");
  chosen.profile = interop::semantic_profile{CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS + 1};
  require(attempt(chosen) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "a profile the SDK does not execute is CUGEO_GEOMETRY_CUDA_UNSUPPORTED");
  chosen = kOptions;
  chosen.point_tile = 0;
  require(attempt(chosen) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "a zero point_tile is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR");
  chosen = kOptions;
  chosen.work_per_launch = 0;
  require(attempt(chosen) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "a zero work_per_launch is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR");
  chosen = kOptions;
  chosen.point_tile = 1;
  chosen.work_per_launch = 1;
  auto session = open(cuda_resource(producer.value()), chosen);
  auto points = bytes({point(1, 2), point(3, 4)}, {true, true}, false, producer.value());
  decode_ok(*session, points->view(), interop::wkb_family::point, producer.value());
}

void no_current_context() {
  rmm::cuda_stream producer;
  auto resource = cuda_resource(producer.value());
  CUcontext current = nullptr;
  require(cuCtxPopCurrent(&current) == CUDA_SUCCESS && current, "pop the fixture context");
  auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<interop::spatial_session> session;
  const auto status = interop::spatial_session::open(kOptions, std::move(resource), &session, &diagnostic);
  require(cuCtxPushCurrent(current) == CUDA_SUCCESS, "restore the fixture context");
  require(status == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && !session, "no current CUDA context is CUGEO_GEOMETRY_CUDA_DEVICE_ERROR");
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
      {"sliced_null_and_empty_int32_offsets", [] { sliced_null_and_empty(false); }},
      {"sliced_null_and_empty_int64_offsets", [] { sliced_null_and_empty(true); }},
      {"child_offset_decode_int32_offsets", [] { child_offset_decode(false); }},
      {"child_offset_decode_int64_offsets", [] { child_offset_decode(true); }},
      {"child_offset_states_string_int32", [] { child_offset_states(false, false); }},
      {"child_offset_states_string_int64", [] { child_offset_states(true, false); }},
      {"child_offset_states_list_int32", [] { child_offset_states(false, true); }},
      {"child_offset_states_list_int64", [] { child_offset_states(true, true); }},
      {"declared_family_and_axes", declared_family_and_axes},
      {"any_family_round_trip", any_family_round_trip},
      {"decode_options", decode_options},
      {"malformed_then_retry", malformed_then_retry},
      {"empty_columns", empty_columns},
      {"not_bytes_is_invalid_argument", not_bytes_is_invalid_argument},
      {"export_round_trip", export_round_trip},
      {"described_column_states", described_column_states},
      {"described_empty_column", described_empty_column},
      {"geometry_export_views", geometry_export_views},
      {"effective_srid_export", effective_srid_export},
      {"stream_ordered_export_spans", stream_ordered_export_spans},
      {"export_offset_width", export_offset_width},
      {"export_row_bound", export_row_bound},
      {"device_budget_capacity", device_budget_capacity},
      {"allocator_bridge", allocator_bridge},
      {"resource_description", resource_description},
      {"session_takes_profile_and_tuning", session_takes_profile_and_tuning},
      {"no_current_context", no_current_context},
  };
  return run_cases(cases);
}
