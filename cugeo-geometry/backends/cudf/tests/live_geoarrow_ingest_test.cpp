// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native GeoArrow ingest: libcudf nested columns and caller-built Arrow C
// Device records enter CugeoGeometryCuda through cugeo_geometry_cuda_geometry_import_arrow_device,
// admitted by this backend's GeoArrow recognizer. Every imported geometry is
// checked against the WKB decode of the same rows (extents, row states and
// point-in-polygon results), PointRowGeometry (a fill) against its source
// rows, and the row gather of decoded Points.
#include "live_stage_support.hpp"

#include "geoarrow_ingest.hpp"
#include "sdk_decode_fault.hpp"
#include "point_row_geometry.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda_runtime_api.h>

#include <limits>
#include <memory>
#include <utility>

namespace {

using cugeo::geometry::cudf::detail::GeoArrowDimensions;
using cugeo::geometry::cudf::detail::GeoArrowFamily;

using Ring = std::vector<std::pair<double, double>>;
using Polygon = std::vector<Ring>;
using Rows = std::vector<std::optional<std::vector<Polygon>>>;  // MultiPolygon rows

// An explicit (nondefault) stream, as the SDK requires; blocking, so it is
// ordered with the legacy-stream column construction above it.
cudaStream_t work_stream() {
  static cudaStream_t stream = [] {
    cudaStream_t created{};
    CHECK(cudaStreamCreate(&created) == cudaSuccess, "create stream");
    return created;
  }();
  return stream;
}

Ring square(double x0, double y0, double size) {
  return {{x0, y0}, {x0 + size, y0}, {x0 + size, y0 + size}, {x0, y0 + size}, {x0, y0}};
}

template <typename T>
std::unique_ptr<::cudf::column> device_column(::cudf::type_id type, std::vector<T> const& host) {
  auto column = ::cudf::make_fixed_width_column(
      ::cudf::data_type{type}, static_cast<::cudf::size_type>(host.size()),
      ::cudf::mask_state::UNALLOCATED, ::cudf::get_default_stream());
  if (!host.empty()) {
    CHECK(cudaMemcpy(column->mutable_view().data<T>(), host.data(), host.size() * sizeof(T),
                     cudaMemcpyHostToDevice) == cudaSuccess,
          "upload column");
  }
  return column;
}

template <typename Offset>
std::unique_ptr<::cudf::column> offsets_column(std::vector<std::int64_t> const& logical) {
  std::vector<Offset> host(logical.begin(), logical.end());
  return device_column(sizeof(Offset) == 4 ? ::cudf::type_id::INT32 : ::cudf::type_id::INT64, host);
}

std::pair<rmm::device_buffer, ::cudf::size_type> mask_of(std::vector<bool> const& valid) {
  // Every allocated word is initialized, padding included.
  auto const bytes =
      ::cudf::bitmask_allocation_size_bytes(static_cast<::cudf::size_type>(valid.size()));
  std::vector<::cudf::bitmask_type> words(bytes / sizeof(::cudf::bitmask_type), 0);
  ::cudf::size_type nulls{};
  for (std::size_t i = 0; i < valid.size(); ++i) {
    if (valid[i]) words[i / 32] |= ::cudf::bitmask_type{1} << (i % 32);
    else ++nulls;
  }
  rmm::device_buffer mask(bytes, ::cudf::get_default_stream());
  CHECK(cudaMemcpy(mask.data(), words.data(), words.size() * sizeof(::cudf::bitmask_type),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        "upload mask");
  return {std::move(mask), nulls};
}

std::unique_ptr<::cudf::column> xy_struct(std::vector<double> const& x, std::vector<double> const& y,
                                        bool with_z = false) {
  std::vector<std::unique_ptr<::cudf::column>> children;
  children.push_back(device_column(::cudf::type_id::FLOAT64, x));
  children.push_back(device_column(::cudf::type_id::FLOAT64, y));
  if (with_z) {
    std::vector<double> z(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) z[i] = 100 + x[i];
    children.push_back(device_column(::cudf::type_id::FLOAT64, z));
  }
  return ::cudf::make_structs_column(static_cast<::cudf::size_type>(x.size()), std::move(children), 0,
                                   {}, ::cudf::get_default_stream());
}

// A geoarrow.multipolygon column: list<list<list<struct<x,y>>>> with the
// requested offset width per level; NULL rows carry an empty range.
template <typename Offset>
std::unique_ptr<::cudf::column> multipolygon_column(Rows const& rows, bool with_z = false) {
  std::vector<std::int64_t> geometry{0}, polygons{0}, rings{0};
  std::vector<double> x, y;
  std::vector<bool> valid;
  for (auto const& row : rows) {
    valid.push_back(row.has_value());
    if (row) {
      for (auto const& polygon : *row) {
        for (auto const& ring : polygon) {
          for (auto const& [px, py] : ring) {
            x.push_back(px);
            y.push_back(py);
          }
          rings.push_back(static_cast<std::int64_t>(x.size()));
        }
        polygons.push_back(static_cast<std::int64_t>(rings.size() - 1));
      }
    }
    geometry.push_back(static_cast<std::int64_t>(polygons.size() - 1));
  }
  auto coordinates = xy_struct(x, y, with_z);
  auto ring_list = ::cudf::make_lists_column(static_cast<::cudf::size_type>(rings.size() - 1),
                                           offsets_column<Offset>(rings), std::move(coordinates),
                                           0, {});
  auto polygon_list = ::cudf::make_lists_column(
      static_cast<::cudf::size_type>(polygons.size() - 1), offsets_column<Offset>(polygons),
      std::move(ring_list), 0, {});
  auto [mask, nulls] = mask_of(valid);
  return ::cudf::make_lists_column(static_cast<::cudf::size_type>(rows.size()),
                                 offsets_column<Offset>(geometry), std::move(polygon_list),
                                 nulls, std::move(mask));
}

std::string hex(std::vector<std::uint8_t> const& bytes) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string out;
  for (auto byte : bytes) {
    out.push_back(digits[byte >> 4]);
    out.push_back(digits[byte & 15]);
  }
  return out;
}

std::vector<std::uint8_t> wkb_multipolygon(std::vector<Polygon> const& polygons) {
  std::vector<std::uint8_t> out;
  auto u32 = [&](std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
  };
  auto f64 = [&](double v) {
    std::uint64_t bits{};
    std::memcpy(&bits, &v, 8);
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(bits >> (8 * i)));
  };
  out.push_back(1);
  u32(6);
  u32(static_cast<std::uint32_t>(polygons.size()));
  for (auto const& polygon : polygons) {
    out.push_back(1);
    u32(3);
    u32(static_cast<std::uint32_t>(polygon.size()));
    for (auto const& ring : polygon) {
      u32(static_cast<std::uint32_t>(ring.size()));
      for (auto const& [px, py] : ring) {
        f64(px);
        f64(py);
      }
    }
  }
  return out;
}

cugeo_geometry_cuda_geometry_identity fresh_identity() {
  auto const version = next_identity();
  cugeo_geometry_cuda_geometry_identity identity{};
  identity.hi = identity.assurance_hi = version.hi;
  identity.lo = identity.assurance_lo = version.lo;
  identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  return identity;
}

cugeo_geometry_cuda_geometry_info geometry_info(Context const& context, cugeo_geometry_cuda_geometry* geometry) {
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  CHECK(cugeo_geometry_cuda_geometry_get_info(context.spatial, geometry, &info, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "geometry info %s", diag.message);
  return info;
}

std::vector<std::uint8_t> row_states(cugeo_geometry_cuda_geometry* geometry) {
  cugeo_geometry_cuda_cuda_geometry_row_state_view view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
  cugeo_geometry_cuda_device_lease* lease{};
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  auto const stream = reinterpret_cast<CUstream>(work_stream());
  CHECK(cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry, stream, &view, &lease, &diag) ==
            CUGEO_GEOMETRY_CUDA_SUCCESS,
        "borrow states %s", diag.message);
  std::vector<std::uint8_t> out(view.length);
  if (view.length != 0) {
    CHECK(cudaMemcpy(out.data(), view.states, view.length, cudaMemcpyDeviceToHost) == cudaSuccess,
          "copy states");
  }
  CHECK(cugeo_geometry_cuda_device_lease_release(lease, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS, "release lease");
  return out;
}

std::vector<std::uint8_t> point_in_region(Context const& context, cugeo_geometry_cuda_geometry* points,
                                          std::uint64_t point_rows, cugeo_geometry_cuda_geometry* regions,
                                          std::uint64_t region_rows) {
  std::vector<std::uint64_t> p, r;
  for (std::uint64_t i = 0; i < point_rows; ++i) {
    for (std::uint64_t j = 0; j < region_rows; ++j) {
      p.push_back(i);
      r.push_back(j);
    }
  }
  cugeo_geometry_cuda_pairing_request request = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_pairing_request);
  request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
  request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
  request.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
  request.pair_count = p.size();
  request.point_indices = p.data();
  request.region_indices = r.data();
  request.point_indices_bytes = p.size() * 8;
  request.region_indices_bytes = r.size() * 8;
  cugeo_geometry_cuda_result* result{};
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  CHECK(cugeo_geometry_cuda_evaluate_pairing(context.spatial, points, regions, &request, &result, nullptr,
                               &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "pairing %s", diag.message);
  std::vector<std::uint8_t> values(p.size()), validity(p.size());
  CHECK(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(), p.size(),
                                        &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "copy booleans");
  cugeo_geometry_cuda_result_release(result);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<std::uint8_t>(values[i] | (validity[i] << 1));
  }
  return values;
}

cugeo_geometry_cuda_geometry* probe_points(Context const& context) {
  // Inside, on an edge, inside a hole, outside, NULL, EMPTY.
  std::vector<double> x{0.5, 4.0, 1.5, 30.0, 0.0, 0.0}, y{0.5, 2.0, 1.5, 30.0, 0.0, 0.0};
  std::vector<std::uint8_t> state{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                  CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL,     CUGEO_GEOMETRY_CUDA_EMPTY};
  auto xc = device_column(::cudf::type_id::FLOAT64, x);
  auto yc = device_column(::cudf::type_id::FLOAT64, y);
  auto sc = device_column(::cudf::type_id::UINT8, state);
  cugeo::geometry::cudf::detail::PointRowGeometry points{
      context.spatial, xc->view(), yc->view(), sc->view(), nullptr, fresh_identity(), context.cuda(),
      context.info.device_ordinal, ::cuda::stream_ref{work_stream()}};
  CHECK(row_states(points.get()) == state, "PointRowGeometry states");
  auto const filled = geometry_info(context, points.get());
  CHECK(filled.kind == CUGEO_GEOMETRY_CUDA_POINT && filled.rows == 6 && filled.vertices == 6 &&
            filled.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT && filled.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY &&
            filled.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID &&
            filled.owned_device_bytes != 0,
        "PointRowGeometry info");
  // Gathered XY equals the NONEMPTY source rows; NULL/EMPTY gather as null.
  std::vector<std::uint64_t> ids{0, 1, 2, 3, 4, 5};
  auto ids_column = device_column(::cudf::type_id::UINT64, ids);
  auto quarantine = cugeo::geometry::cudf_interop::lease_quarantine<cugeo_geometry_cuda_device_lease>{};
  auto gathered = cugeo::geometry::cudf::detail::gather_point_rows(
      context.spatial, points.get(), ids_column->view().data<std::uint64_t>(), ids.size(),
      context.cuda(), context.info.device_ordinal, ::cuda::stream_ref{work_stream()},
      rmm::mr::get_current_device_resource_ref(), quarantine);
  std::vector<double> gx(ids.size()), gy(ids.size());
  std::vector<std::uint8_t> gs(ids.size());
  auto const view = gathered->view();
  CHECK(cudaMemcpy(gx.data(), view.column(0).data<double>(), gx.size() * 8,
                   cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(gy.data(), view.column(1).data<double>(), gy.size() * 8,
                       cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(gs.data(), view.column(2).data<std::uint8_t>(), gs.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess,
        "copy gathered rows");
  CHECK(gs == state, "gathered states");
  for (std::size_t i = 0; i < 4; ++i) CHECK(gx[i] == x[i] && gy[i] == y[i], "gathered XY");
  std::vector<std::int32_t> const labels{4326,4326,3857,0,0,3857};
  auto srids=device_column(::cudf::type_id::INT32,labels);
  auto identity=fresh_identity();
  identity.srid=0;identity.srid_mode=CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
  auto const srid_view=srids->view();
  cugeo::geometry::cudf::detail::PointRowGeometry labeled{
      context.spatial,xc->view(),yc->view(),sc->view(),&srid_view,identity,context.cuda(),
      context.info.device_ordinal,::cuda::stream_ref{work_stream()}};
  auto carried=cugeo::geometry::cudf::detail::gather_point_rows(
      context.spatial,labeled.get(),ids_column->view().data<std::uint64_t>(),ids.size(),
      context.cuda(),context.info.device_ordinal,::cuda::stream_ref{work_stream()},
      rmm::mr::get_current_device_resource_ref(),quarantine);
  std::vector<std::int32_t> observed(labels.size());
  CHECK(cudaMemcpy(observed.data(),carried->view().column(3).data<std::int32_t>(),observed.size()*sizeof(std::int32_t),
                   cudaMemcpyDeviceToHost)==cudaSuccess,"copy carried Point labels");
  for (std::size_t i=0;i<labels.size();++i)
    if (state[i]!=CUGEO_GEOMETRY_CUDA_NULL) CHECK(observed[i]==labels[i],"carried Point SRID label");
  cugeo_geometry_cuda_geometry_retain(points.get());
  return points.get();
}

cugeo_geometry_cuda_geometry* decode_rows(Context const& context, Rows const& rows) {
  std::vector<std::string> hexes;
  for (auto const& row : rows) hexes.push_back(row ? hex(wkb_multipolygon(*row)) : std::string{});
  std::vector<char const*> pointers;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    pointers.push_back(rows[i] ? hexes[i].c_str() : nullptr);
  }
  return decode_wkb(context, pointers, CUGEO_GEOMETRY_CUDA_REGION).geometry;
}

void expect_same(Context const& context, cugeo_geometry_cuda_geometry* probe, cugeo_geometry_cuda_geometry* imported,
                 cugeo_geometry_cuda_geometry* decoded, char const* what) {
  auto const a = geometry_info(context, imported);
  auto const b = geometry_info(context, decoded);
  CHECK(a.kind == CUGEO_GEOMETRY_CUDA_REGION && a.rows == b.rows && a.parts == b.parts && a.rings == b.rings &&
            a.vertices == b.vertices,
        "%s extents %llu/%llu/%llu/%llu vs %llu/%llu/%llu/%llu", what,
        static_cast<unsigned long long>(a.rows), static_cast<unsigned long long>(a.parts),
        static_cast<unsigned long long>(a.rings), static_cast<unsigned long long>(a.vertices),
        static_cast<unsigned long long>(b.rows), static_cast<unsigned long long>(b.parts),
        static_cast<unsigned long long>(b.rings), static_cast<unsigned long long>(b.vertices));
  CHECK(row_states(imported) == row_states(decoded), "%s row states", what);
  auto const pa = point_in_region(context, probe, 6, imported, a.rows);
  CHECK(pa == point_in_region(context, probe, 6, decoded, b.rows), "%s predicates", what);
  CHECK(std::count(pa.begin(), pa.end(), std::uint8_t{3}) > 0, "%s has matches", what);
}

template <typename Call>
cugeo_geometry_cudf_status status_of(Call&& call) {
  try {
    call();
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    return error.status();
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

void point_row_rejections(Context const& context) {
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  auto const build = [&](std::vector<double> const& x, std::vector<double> const& y,
                         std::vector<std::uint8_t> const& state) {
    auto xc = device_column(::cudf::type_id::FLOAT64, x);
    auto yc = device_column(::cudf::type_id::FLOAT64, y);
    auto sc = device_column(::cudf::type_id::UINT8, state);
    return status_of([&] {
      cugeo::geometry::cudf::detail::PointRowGeometry points{
          context.spatial, xc->view(), yc->view(), sc->view(), nullptr, fresh_identity(),
          context.cuda(), context.info.device_ordinal, ::cuda::stream_ref{work_stream()}};
      CHECK(points.rows() == x.size() && geometry_info(context, points.get()).rows == x.size(),
            "PointRowGeometry rows");
    });
  };
  CHECK(build({}, {}, {}) == CUGEO_GEOMETRY_CUDF_SUCCESS, "empty selection");
  CHECK(build({1, nan}, {1, nan}, {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY}) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "EMPTY NaN row");
  CHECK(build({1, nan}, {1, nan}, {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY}) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "NONEMPTY NaN/NaN row");
  CHECK(build({1, 1}, {1, std::numeric_limits<double>::infinity()},
              {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY}) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "NONEMPTY infinite row");
  CHECK(build({1, 1}, {1, 1}, {CUGEO_GEOMETRY_CUDA_NONEMPTY, 3}) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "unknown state");
  CHECK(build({nan, -std::numeric_limits<double>::infinity()}, {nan, 0},
              {CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY}) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "non-finite XY under NULL/EMPTY rows");
  std::printf("PointRowGeometry rows and state refusals PASS\n");
}

std::string wkb_point(double x, double y) {
  std::vector<std::uint8_t> out{1, 1, 0, 0, 0};
  for (auto value : {x, y}) {
    std::uint64_t bits{};
    std::memcpy(&bits, &value, 8);
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(bits >> (8 * i)));
  }
  return hex(out);
}

// Stages compact decoded Points with cugeo_geometry_cuda_geometry_gather_device, whose
// output may carry VALID only when its sources do: this test declares its
// decoded column VALID, and the decode publishes the declaration. The gather
// copies rows exactly, repeats, NULL and EMPTY rows included.
void decoded_point_gather(Context const& context) {
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  auto const a = wkb_point(1.5, -2.25), b = wkb_point(3, 4), empty = wkb_point(nan, nan);
  auto const decoded =
      decode_wkb(context, {a.c_str(), nullptr, empty.c_str(), b.c_str()}, CUGEO_GEOMETRY_CUDA_POINT);
  CHECK(decoded.info.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID &&
            decoded.info.identity.assurance_hi == decoded.version.hi &&
            decoded.info.identity.assurance_lo == decoded.version.lo,
        "decoded Points carry VALID assurance");
  std::vector<std::uint64_t> const rows{3, 0, 1, 2, 3, 0};
  auto rows_column = device_column(::cudf::type_id::UINT64, rows);
  cugeo_geometry_cuda_cuda_geometry_gather_desc selection = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_gather_desc);
  selection.count = rows.size();
  selection.rows = rows_column->view().data<std::uint64_t>();
  selection.rows_bytes = rows.size() * sizeof(std::uint64_t);
  selection.identity = fresh_identity();
  selection.cuda_context = context.cuda();
  selection.producer_stream = reinterpret_cast<CUstream>(work_stream());
  selection.device_ordinal = context.info.device_ordinal;
  cugeo_geometry_cuda_geometry* source = decoded.geometry;
  cugeo_geometry_cuda_geometry* gathered{};
  cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  CHECK(cugeo_geometry_cuda_geometry_gather_device(context.spatial, &source, 1, &selection, &gathered, &stats,
                                     &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
            gathered != nullptr,
        "gather decoded Points: %s", diag.message);
  auto const info = geometry_info(context, gathered);
  CHECK(info.kind == CUGEO_GEOMETRY_CUDA_POINT && info.rows == rows.size() &&
            info.identity.hi == selection.identity.hi &&
            info.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID && info.owned_device_bytes != 0,
        "gathered Point info");
  std::vector<std::uint8_t> const states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL,
                                         CUGEO_GEOMETRY_CUDA_EMPTY,    CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY};
  CHECK(row_states(gathered) == states, "gathered row states");
  // XY through the coordinate gather of every gathered row.
  std::vector<std::uint64_t> all(rows.size());
  for (std::size_t i = 0; i < all.size(); ++i) all[i] = i;
  auto all_column = device_column(::cudf::type_id::UINT64, all);
  auto const xy = cugeo::geometry::cudf::detail::gather_point_rows(
      context.spatial, gathered, all_column->view().data<std::uint64_t>(), all.size(),
      context.cuda(), context.info.device_ordinal, ::cuda::stream_ref{work_stream()},
      rmm::mr::get_current_device_resource_ref(),
      cugeo::geometry::cudf_interop::lease_quarantine<cugeo_geometry_cuda_device_lease>{});
  std::vector<double> gx(all.size()), gy(all.size());
  CHECK(cudaMemcpy(gx.data(), xy->view().column(0).data<double>(), gx.size() * 8,
                   cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(gy.data(), xy->view().column(1).data<double>(), gy.size() * 8,
                       cudaMemcpyDeviceToHost) == cudaSuccess,
        "copy gathered XY");
  std::vector<double> const ex{3, 1.5, 0, 0, 3, 1.5}, ey{4, -2.25, 0, 0, 4, -2.25};
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (states[i] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
    CHECK(std::memcmp(&gx[i], &ex[i], 8) == 0 && std::memcmp(&gy[i], &ey[i], 8) == 0,
          "gathered XY row %zu", i);
  }
  cugeo_geometry_cuda_geometry_release(gathered);
  cugeo_geometry_cuda_geometry_release(decoded.geometry);
  std::printf("decoded Point gather (VALID assurance, repeats, NULL, EMPTY) PASS\n");
}

void struct_child_nulls(Context const& context) {
  // make_structs_column pushes the struct's nulls down into x and y; those
  // child nulls sit under NULL rows and are admitted, sliced or not.
  auto const stream = ::cuda::stream_ref{work_stream()};
  auto const points = [&](std::vector<bool> const& parent, std::vector<bool> const& child) {
    std::vector<std::unique_ptr<::cudf::column>> children;
    for (int k = 0; k < 2; ++k) {
      auto column = device_column(::cudf::type_id::FLOAT64, std::vector<double>{1, 2, 3, 4});
      auto [mask, nulls] = mask_of(child);
      if (nulls != 0) column->set_null_mask(std::move(mask), nulls);
      children.push_back(std::move(column));
    }
    auto [mask, nulls] = mask_of(parent);
    return ::cudf::make_structs_column(4, std::move(children), nulls, std::move(mask),
                                     ::cudf::get_default_stream());
  };
  auto const import = [&](::cudf::column_view const& view) {
    return cugeo::geometry::cudf::detail::import_geoarrow_column(
        context.spatial, view, GeoArrowFamily::point, GeoArrowDimensions::xy, CUGEO_GEOMETRY_CUDA_POINT,
        fresh_identity(), context.info.device_ordinal, stream);
  };
  auto pushed = points({true, false, true, true}, {true, true, true, true});
  CHECK(pushed->child(0).null_count() == 1, "libcudf pushed the struct null into x");
  auto* whole = import(pushed->view());
  CHECK(row_states(whole) == std::vector<std::uint8_t>({CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL,
                                                        CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY}),
        "pushed-down child nulls");
  cugeo_geometry_cuda_geometry_release(whole);
  auto* sliced = import(::cudf::slice(pushed->view(), {1, 4}).front());
  CHECK(row_states(sliced) ==
            std::vector<std::uint8_t>({CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY}),
        "sliced pushed-down child nulls");
  cugeo_geometry_cuda_geometry_release(sliced);
  // Child null at row 2 under a valid parent row.
  auto orphan = points({true, false, true, true}, {true, true, false, true});
  CHECK(status_of([&] { (void)import(orphan->view()); }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
        "child null under a valid row");
  // A slice that excludes the orphan child null is admitted.
  auto* excluded = import(::cudf::slice(orphan->view(), {0, 2}).front());
  CHECK(row_states(excluded) == std::vector<std::uint8_t>({CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL}),
        "slice excluding the child null");
  cugeo_geometry_cuda_geometry_release(excluded);
  std::printf("struct child nulls under NULL rows PASS\n");
}

void cudf_columns(Context const& context, cugeo_geometry_cuda_geometry* probe) {
  Rows const rows{
      std::vector<Polygon>{{square(0, 0, 4), square(1, 1, 1)}, {square(8, 8, 2)}},
      std::nullopt,
      std::vector<Polygon>{},
      std::vector<Polygon>{{square(2, 0, 4)}},
      std::vector<Polygon>{{square(-3, -3, 1)}},
  };
  auto const stream = ::cuda::stream_ref{work_stream()};
  for (bool wide : {false, true}) {
    auto column = wide ? multipolygon_column<std::int64_t>(rows)
                       : multipolygon_column<std::int32_t>(rows);
    // Whole column, then a slice starting at a NULL row (nonzero offsets).
    for (auto const& [begin, end] : {std::pair{0, 5}, std::pair{1, 4}}) {
      auto const view = ::cudf::slice(column->view(), {begin, end}).front();
      auto* imported = cugeo::geometry::cudf::detail::import_geoarrow_column(
          context.spatial, view, GeoArrowFamily::multipolygon, GeoArrowDimensions::xy,
          CUGEO_GEOMETRY_CUDA_REGION, fresh_identity(), context.info.device_ordinal, stream);
      Rows const expected(rows.begin() + begin, rows.begin() + end);
      auto* decoded = decode_rows(context, expected);
      expect_same(context, probe, imported, decoded, wide ? "int64 cudf column" : "int32 cudf column");
      cugeo_geometry_cuda_geometry_release(imported);
      cugeo_geometry_cuda_geometry_release(decoded);
    }
  }
  // XYZ retains Z (axes evidence), a wrong family/dimension is caught by the
  // recognizer's own check, and nested nulls are rejected.
  auto xyz = multipolygon_column<std::int32_t>(rows, true);
  auto* imported = cugeo::geometry::cudf::detail::import_geoarrow_column(
      context.spatial, xyz->view(), GeoArrowFamily::multipolygon, GeoArrowDimensions::xyz,
      CUGEO_GEOMETRY_CUDA_REGION, fresh_identity(), context.info.device_ordinal, stream);
  CHECK(geometry_info(context, imported).axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ, "XYZ axes");
  cugeo_geometry_cuda_geometry_release(imported);
  CHECK(status_of([&] {
          (void)cugeo::geometry::cudf::detail::import_geoarrow_column(
              context.spatial, xyz->view(), GeoArrowFamily::multipolygon, GeoArrowDimensions::xy,
              CUGEO_GEOMETRY_CUDA_REGION, fresh_identity(), context.info.device_ordinal, stream);
        }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
        "dimension mismatch");
  CHECK(status_of([&] {
          (void)cugeo::geometry::cudf::detail::import_geoarrow_column(
              context.spatial, xyz->view(), GeoArrowFamily::polygon, GeoArrowDimensions::xyz,
              CUGEO_GEOMETRY_CUDA_REGION, fresh_identity(), context.info.device_ordinal, stream);
        }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
        "depth mismatch");
  // A NULL coordinate child.
  auto nested = multipolygon_column<std::int32_t>(rows);
  {
    auto coords = nested->child(1).child(1).child(1).child(0).view();
    auto [mask, nulls] = mask_of(std::vector<bool>(static_cast<std::size_t>(coords.size()), false));
    nested->child(1).child(1).child(1).child(0).set_null_mask(std::move(mask), nulls);
  }
  CHECK(status_of([&] {
          (void)cugeo::geometry::cudf::detail::import_geoarrow_column(
              context.spatial, nested->view(), GeoArrowFamily::multipolygon,
              GeoArrowDimensions::xy, CUGEO_GEOMETRY_CUDA_REGION, fresh_identity(),
              context.info.device_ordinal, stream);
        }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
        "nested nulls");
  // Unclosed rings are malformed data from the SDK import.
  Rows const open{std::vector<Polygon>{{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}}}};
  auto unclosed = multipolygon_column<std::int32_t>(open);
  CHECK(status_of([&] {
          (void)cugeo::geometry::cudf::detail::import_geoarrow_column(
              context.spatial, unclosed->view(), GeoArrowFamily::multipolygon,
              GeoArrowDimensions::xy, CUGEO_GEOMETRY_CUDA_REGION, fresh_identity(),
              context.info.device_ordinal, stream);
        }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
        "unclosed ring");
  std::printf("cudf nested columns through GeoArrow import PASS\n");
}

void release_schema(ArrowSchema* schema) { schema->release = nullptr; }
void release_array(ArrowArray* array) { array->release = nullptr; }

void public_bridge(Context const& context) {
  // A geoarrow.point struct<x,y> over device buffers, built by hand.
  std::vector<double> x{1, 2, 3}, y{4, 5, 6};
  auto xc = device_column(::cudf::type_id::FLOAT64, x);
  auto yc = device_column(::cudf::type_id::FLOAT64, y);
  std::string metadata;
  auto put = [&](std::string_view text) {
    auto const size = static_cast<std::int32_t>(text.size());
    metadata.append(reinterpret_cast<char const*>(&size), 4);
    metadata.append(text);
  };
  std::int32_t const one = 1;
  metadata.append(reinterpret_cast<char const*>(&one), 4);
  put("ARROW:extension:name");
  put("geoarrow.point");
  ArrowSchema sx{}, sy{}, top{};
  sx.format = sy.format = "g";
  sx.name = "x";
  sy.name = "y";
  sx.release = sy.release = top.release = release_schema;
  ArrowSchema* schema_children[] = {&sx, &sy};
  top.format = "+s";
  top.name = "geometry";
  top.flags = ARROW_FLAG_NULLABLE;
  top.metadata = metadata.data();
  top.n_children = 2;
  top.children = schema_children;
  void const* bx[] = {nullptr, xc->view().data<double>()};
  void const* by[] = {nullptr, yc->view().data<double>()};
  void const* bt[] = {nullptr};
  ArrowArray ax{}, ay{}, at{};
  ax.length = ay.length = at.length = 3;
  ax.n_buffers = ay.n_buffers = 2;
  at.n_buffers = 1;
  ax.buffers = bx;
  ay.buffers = by;
  at.buffers = bt;
  ax.release = ay.release = at.release = release_array;
  ArrowArray* array_children[] = {&ax, &ay};
  at.n_children = 2;
  at.children = array_children;
  ArrowDeviceArray device{};
  device.array = at;
  device.device_type = ARROW_DEVICE_CUDA;
  device.device_id = context.info.device_ordinal;
  CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync uploads");

  cugeo_geometry_cuda_cuda_geoarrow_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
  desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
  desc.schema = &top;
  desc.array = &device;
  desc.identity = fresh_identity();
  auto const run = [&](cugeo_geometry_cudf_status expected, char const* what) {
    void* geometry = reinterpret_cast<void*>(std::uintptr_t{1});
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    auto diag = diagnostic();
    auto const status =
        cugeo_geometry_cudf_context_import_geoarrow_device(context.value, &desc, &geometry, &info, &diag);
    CHECK(status == expected, "%s: status %d %s", what, status, diag.message);
    CHECK((status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (geometry != nullptr), "%s output", what);
    if (geometry != nullptr) {
      CHECK(info.kind == CUGEO_GEOMETRY_CUDA_POINT && info.rows == 3 && info.vertices == 3, "%s info", what);
      cugeo_geometry_cudf_spatial_geometry_release(geometry);
    }
  };
  run(CUGEO_GEOMETRY_CUDF_SUCCESS, "bridge point import");
  using cugeo::geometry::cudf::detail::SdkStatusMap;
  for (auto const& [srid, row] : {std::pair{std::int32_t{0}, &SdkStatusMap::undeclared_decode},
                                 std::pair{std::int32_t{4326}, &SdkStatusMap::decode}}) {
    desc.identity.srid = srid;
    for (auto const& fault : sdk_decode_fault::kFaults) {
      sdk_decode_fault::Armed const armed{fault};
      void* geometry = reinterpret_cast<void*>(std::uintptr_t{1});
      cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
      auto diag = diagnostic();
      auto const status =
          cugeo_geometry_cudf_context_import_geoarrow_device(context.value, &desc, &geometry, &info, &diag);
      sdk_decode_fault::expect(fault, row, status, diag.message);
      CHECK(geometry == nullptr, "'%s' publishes no geometry", fault.name);
    }
  }
  desc.identity.srid = 0;
  top.metadata = nullptr;
  run(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "non-GeoArrow field");
  top.metadata = metadata.data();
  sy.name = "z";
  run(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, "malformed GeoArrow layout");
  sy.name = "y";
  device.device_type = ARROW_DEVICE_CPU;
  run(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "CPU device");
  device.device_type = ARROW_DEVICE_CUDA;
  desc.kind = CUGEO_GEOMETRY_CUDA_REGION;
  run(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "Point under a Region request");
  desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
  desc.struct_size = 8;
  run(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "short descriptor");
  desc.struct_size = sizeof(desc);
  std::uint64_t* failure_word = nullptr;
  CHECK(cudaMalloc(&failure_word, sizeof(std::uint64_t)) == cudaSuccess, "failure word");
  desc.stream = reinterpret_cast<CUstream>(cudaStreamPerThread);
  run(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "stream-ordered descriptor");
  desc.stream = nullptr;
  desc.failure = failure_word;
  run(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "descriptor with a failure word");
  desc.failure = nullptr;
  CHECK(cudaFree(failure_word) == cudaSuccess, "failure word release");
  run(CUGEO_GEOMETRY_CUDF_SUCCESS, "bridge point import after rejections");
  void* geometry = reinterpret_cast<void*>(std::uintptr_t{1});
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_context_import_geoarrow_device(context.value, nullptr, &geometry, &info, &diag) ==
                CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT &&
            geometry == nullptr,
        "null descriptor");
  std::printf("public GeoArrow bridge PASS\n");
}

}

int main() {
  static_cast<void>(&import_trip);  // shared stage support; unused here
  Context context;
  auto const baseline = context.spatial_owned_bytes();
  auto* probe = probe_points(context);
  std::printf("PointRowGeometry fill PASS\n");
  point_row_rejections(context);
  decoded_point_gather(context);
  struct_child_nulls(context);
  cudf_columns(context, probe);
  public_bridge(context);
  cugeo_geometry_cuda_geometry_release(probe);
  CHECK(context.spatial_owned_bytes() == baseline, "no retained spatial storage");
  std::printf("live GeoArrow ingest PASS\n");
  return 0;
}
