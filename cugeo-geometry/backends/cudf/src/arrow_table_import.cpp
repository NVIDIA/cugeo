// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "arrow_table_import.hpp"
#include "source_columns_table.hpp"

#include "api_boundary.hpp"
#include "arrow_schema_metadata.hpp"
#include "geometry_occurrences.hpp"
#include "geometry_literal_contract.hpp"
#include "context_core.hpp"
#include "cuda_failure.hpp"
#include "geoarrow_ingest.hpp"
#include "geoarrow_schema.hpp"
#include "geometry_export.hpp"
#include "handles.hpp"
#include "identity.hpp"
#include "logical_type_contract.hpp"
#include "native_context_state.hpp"
#include "native_table_admission.hpp"
#include "native_result_state.hpp"
#include "native_table_state.hpp"
#include "parquet_column_view.hpp"
#include "parquet_source_internal.hpp"
#include "parquet_timestamp_rounding.hpp"
#include "process_identity.hpp"
#include "result_geoarrow.hpp"
#include "result_handle.hpp"
#include "spatial_status.hpp"
#include "wkb_record_errors.hpp"
#include "parquet_geoarrow.hpp"
#include "runtime_bridge.hpp"
#include "provider_lifecycle.hpp"
#include "table_records.hpp"
#include "text_offsets.hpp"

#include <cugeo/geometry/metadata/geoarrow.h>
#include <cugeo/geometry/cudf_interop/interop/geometry_export.hpp>
#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cugeo/geometry/cudf_interop/runtime/identity.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/filling.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/traits.hpp>
#include <rmm/aligned.hpp>
#include <rmm/device_uvector.hpp>

#include <cugeo/geometry/cuda/api.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

using parquet_source_internal::fixed_bytes;

constexpr auto kRows = static_cast<std::int64_t>(std::numeric_limits<::cudf::size_type>::max());

enum class Kind : std::uint8_t {
  opaque,
  fixed,
  boolean,
  text,
  binary,
  decimal,
  seconds,
  nanoseconds,
  geoarrow,
};

// How one source column is read from its batches and published.
struct ColumnPlan final {
  SourceColumnMetadata meta;
  Kind kind{Kind::opaque};
  ::cudf::data_type type{::cudf::type_id::EMPTY};
  // Value bytes of fixed, decimal and time columns; offset bytes of text and
  // binary columns.
  int width{};
  bool view_layout{};
  std::uint32_t declared{};
  std::uint32_t wkb_declared_family_mask{};
  std::optional<std::int32_t> srid_check;
  ArrowSchema const* field{};
};

// One batch's column on the device: rows of the batch, the producer's null
// count (-1 unknown), the Arrow validity bitmap with its bit offset, the
// first value (fixed and decimal), the Boolean bitmap with its bit offset,
// or the offset of the first row and the bytes the offsets address.
struct DeviceColumn final {
  ::cudf::size_type rows{};
  std::int64_t null_count{-1};
  std::uint8_t const* validity{};
  std::uint64_t validity_bit{};
  std::uint8_t const* values{};
  std::uint64_t value_bit{};
  void const* offsets{};
  // The data buffer of a text or binary column; its first byte is the byte
  // at offset value chars_base.
  std::uint8_t const* chars{};
  std::int64_t chars_base{};
  // A native GeoArrow mirror, or a CUDA view array's host metadata.
  ArrowArray const* array{};
  arrow_import::BinaryViews views{};
  rmm::device_buffer view_offsets{};
};

// The null count of rows [offset, offset + rows) of a child array: its own
// null_count when the window is the child's whole extent, 0 when the child
// has no nulls, and -1 (unknown) otherwise, as when a parent slices it.
std::int64_t window_null_count(ArrowArray const& array, std::int64_t offset, std::int64_t rows) {
  if (array.null_count == 0) return 0;
  return offset == array.offset && rows == array.length ? array.null_count : -1;
}

struct Published final {
  ::cudf::column_view view;
  std::unique_ptr<::cudf::column> owned;
  // Payload bytes of a text or binary column.
  std::int64_t payload_bytes{};
};

// The device facts of one batch's columns. survey writes each column's null
// count and text extent, read once to size its normalization, and after the
// columns' slots the windows of the batch's CUDA GeoArrow trees, read with
// them; the value range checks write each column's failure word, and a
// GeoArrow column's import and WKB export their failure words, NULL count and
// payload bytes, read once when the batch completes.
struct BatchFacts final {
  static constexpr std::size_t kNulls = 0;
  static constexpr std::size_t kFirst = 1;
  static constexpr std::size_t kLast = 2;
  static constexpr std::size_t kStep = 3;
  static constexpr std::size_t kFailure = 4;
  static constexpr std::size_t kImport = 5;
  // CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS words, indexed by cugeo_geometry_cuda_stream_outcome_word.
  static constexpr std::size_t kOutcome = 6;
  static constexpr std::size_t kSlots = kOutcome + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS;
  rmm::device_buffer device;
  std::vector<std::int64_t> host;
  // Each column's owned validity mask; empty when it has none.
  std::vector<rmm::device_buffer> masks;
  // The first word of the window records.
  std::size_t windows{};

  std::int64_t* slots(std::size_t column) noexcept {
    return static_cast<std::int64_t*>(device.data()) + column * kSlots;
  }
  std::int64_t const* facts(std::size_t column) const noexcept {
    return host.data() + column * kSlots;
  }
  // The window records, derived, once survey returns.
  std::span<std::int64_t const> derived() const noexcept {
    return std::span<std::int64_t const>{host}.subspan(windows);
  }
};

// The facts of a column with no rows.
constexpr std::array<std::int64_t, BatchFacts::kSlots> kNoFacts{
    0, 0, 0, arrow_import::kNoRow, arrow_import::kNoRow, 0, 0, 0, 0};

bool has_unrepresented_storage(Kind kind) noexcept { return kind == Kind::opaque; }

std::uint64_t buffer_bytes(rmm::device_buffer const& buffer) noexcept {
  return static_cast<std::uint64_t>(buffer.size());
}

[[noreturn]] void refuse(cugeo_geometry_cudf_status status, std::string message) {
  throw StatusError(status, message);
}

std::string column_label(std::string_view name) {
  return "Arrow column \"" + std::string{name} + "\"";
}

// Entries [start] and [start + count] of a host Arrow offsets buffer of
// `width` (4 or 8) bytes per entry, the ends of the child range those
// elements address. Refused as CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH naming `label` when the
// first is negative or the second smaller. Reads only those two entries.
std::pair<std::int64_t, std::int64_t> host_offsets_window(std::uint8_t const* offsets, int width,
                                                          std::int64_t start, std::int64_t count,
                                                          std::string const& label) {
  auto const read = [&](std::int64_t index) -> std::int64_t {
    if (width == 4) {
      std::int32_t value{};
      std::memcpy(&value, offsets + index * 4, 4);
      return value;
    }
    std::int64_t value{};
    std::memcpy(&value, offsets + index * 8, 8);
    return value;
  };
  auto const begin = read(start);
  auto const end = read(start + count);
  if (begin < 0) refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, label + " has negative offsets");
  if (end < begin) refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, label + " has decreasing offsets");
  return {begin, end};
}

// List views and dictionaries anywhere in the schema: refused before any
// buffer is read. Diagnostics name the top-level column holding the node.
void refuse_unsupported_layouts(ArrowSchema const& node, std::string_view column, int depth) {
  if (depth > 64) refuse(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, column_label(column) + " nests too deeply");
  if (node.format == nullptr) refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, column_label(column) + " has no format");
  std::string_view const format{node.format};
  if (node.dictionary != nullptr)
    refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, column_label(column) +
                                     " is dictionary-encoded, which registration does not read; "
                                     "decode it before registering");
  if (format == "+vl" || format == "+vL")
    refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, column_label(column) + " is an Arrow list view (format \"" +
                                     std::string{format} +
                                     "\"), which registration does not read");
  if (node.n_children < 0 || (node.n_children > 0 && node.children == nullptr))
    refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, column_label(column) + " has malformed children");
  for (std::int64_t child = 0; child < node.n_children; ++child) {
    if (node.children[child] == nullptr)
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, column_label(column) + " has a null child");
    auto const& next = *node.children[child];
    refuse_unsupported_layouts(
        next, depth == 0 && next.name != nullptr ? std::string_view{next.name} : column,
        depth + 1);
  }
}

void opaque(ColumnPlan& plan, std::uint32_t source) {
  plan.kind = Kind::opaque;
  plan.meta.source_type = source;
  plan.meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE;
  plan.meta.decimal_precision = 0;
  plan.meta.decimal_scale = 0;
  plan.meta.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE;
  plan.meta.timestamp_adjusted_to_utc = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
}

void fixed(ColumnPlan& plan, ::cudf::type_id id, int width) {
  plan.kind = Kind::fixed;
  plan.type = ::cudf::data_type{id};
  plan.width = width;
  plan.meta.source_type = parquet_source_internal::source_type(id);
  plan.meta.logical_type = parquet_source_internal::logical_type(id);
}

std::optional<std::int32_t> parse_int(std::string_view text) {
  if (text.empty() || text.size() > 9) return std::nullopt;
  std::int32_t value{};
  for (auto const digit : text) {
    if (digit < '0' || digit > '9') return std::nullopt;
    value = value * 10 + (digit - '0');
  }
  return value;
}

void plan_decimal(ColumnPlan& plan, std::string_view parameters) {
  auto const comma = parameters.find(',');
  if (comma == std::string_view::npos) return opaque(plan, CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL);
  auto const precision = parse_int(parameters.substr(0, comma));
  auto rest = parameters.substr(comma + 1);
  auto const second = rest.find(',');
  auto const scale_text = rest.substr(0, second);
  auto const negative = !scale_text.empty() && scale_text.front() == '-';
  auto const scale = parse_int(negative ? scale_text.substr(1) : scale_text);
  auto bits = std::optional<std::int32_t>{128};
  if (second != std::string_view::npos) bits = parse_int(rest.substr(second + 1));
  if (!precision || !scale || !bits ||
      (*bits != 32 && *bits != 64 && *bits != 128 && *bits != 256))
    refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, column_label(plan.meta.name) + " has a malformed decimal format");
  if (negative || *precision < 1 || *precision > 38 || *scale > *precision)
    return opaque(plan, CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL);
  plan.meta.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL;
  plan.meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
  plan.meta.decimal_precision = *precision;
  plan.meta.decimal_scale = *scale;
  plan.kind = Kind::decimal;
  plan.width = *bits / 8;
  plan.type = ::cudf::data_type{decimal_type_id(*precision), -*scale};
}

void plan_time(ColumnPlan& plan, std::string_view format) {
  auto const timestamp = format[1] == 's';
  if (format.size() < 3) return opaque(plan, CUGEO_GEOMETRY_CUDF_SOURCE_OTHER);
  auto const unit = format[2];
  std::string_view zone;
  if (timestamp) {
    if (format.size() < 4 || format[3] != ':') return opaque(plan, CUGEO_GEOMETRY_CUDF_SOURCE_OTHER);
    zone = format.substr(4);
  } else if (format.size() != 3) {
    return opaque(plan, CUGEO_GEOMETRY_CUDF_SOURCE_OTHER);
  }
  auto const coarse = unit == 's' || unit == 'm';
  if (unit != 's' && unit != 'm' && unit != 'u' && unit != 'n')
    return opaque(plan, CUGEO_GEOMETRY_CUDF_SOURCE_OTHER);
  using ::cudf::type_id;
  plan.meta.source_type = timestamp ? CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP : CUGEO_GEOMETRY_CUDF_SOURCE_INT64;
  plan.meta.logical_type = timestamp ? CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP : CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
  plan.meta.time_unit = coarse ? CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND : CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
  plan.meta.timestamp_adjusted_to_utc =
      !timestamp      ? CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE
      : zone.empty()  ? CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE
                      : CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE;
  plan.type = ::cudf::data_type{
      coarse ? (timestamp ? type_id::TIMESTAMP_MILLISECONDS : type_id::DURATION_MILLISECONDS)
             : (timestamp ? type_id::TIMESTAMP_MICROSECONDS : type_id::DURATION_MICROSECONDS)};
  plan.width = 8;
  plan.kind = unit == 's' ? Kind::seconds : unit == 'n' ? Kind::nanoseconds : Kind::fixed;
}

void plan_format(ColumnPlan& plan, std::string_view format) {
  using ::cudf::type_id;
  if (format == "b") {
    plan.kind = Kind::boolean;
    plan.type = ::cudf::data_type{type_id::BOOL8};
    plan.meta.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8;
    plan.meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
  } else if (format == "i") {
    fixed(plan, type_id::INT32, 4);
  } else if (format == "l") {
    fixed(plan, type_id::INT64, 8);
  } else if (format == "g") {
    fixed(plan, type_id::FLOAT64, 8);
  } else if (format == "tdD") {
    fixed(plan, type_id::TIMESTAMP_DAYS, 4);
  } else if (format == "c" || format == "C" || format == "s" || format == "S" ||
             format == "I" || format == "L" || format == "f") {
    static constexpr std::array<std::pair<char, type_id>, 7> kSmall{{
        {'c', type_id::INT8}, {'C', type_id::UINT8}, {'s', type_id::INT16},
        {'S', type_id::UINT16}, {'I', type_id::UINT32}, {'L', type_id::UINT64},
        {'f', type_id::FLOAT32}}};
    auto const found = std::find_if(kSmall.begin(), kSmall.end(),
                                    [&](auto const& entry) { return entry.first == format[0]; });
    opaque(plan, parquet_source_internal::source_type(found->second));
  } else if (format == "u" || format == "U" || format == "vu") {
    plan.kind = Kind::text;
    plan.type = ::cudf::data_type{type_id::STRING};
    plan.width = format == "u" ? 4 : 8;
    plan.view_layout = format == "vu";
    plan.meta.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_TEXT;
    plan.meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
  } else if (format == "z" || format == "Z" || format == "vz") {
    plan.kind = Kind::binary;
    plan.type = ::cudf::data_type{type_id::STRING};
    plan.width = format == "z" ? 4 : 8;
    plan.view_layout = format == "vz";
    plan.meta.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
    plan.meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
  } else if (format.starts_with("d:")) {
    plan_decimal(plan, format.substr(2));
  } else if (format.starts_with("ts") || format.starts_with("tD")) {
    plan_time(plan, format);
  } else if (format == "+l" || format == "+L") {
    opaque(plan, CUGEO_GEOMETRY_CUDF_SOURCE_LIST);
  } else if (format == "+s") {
    opaque(plan, CUGEO_GEOMETRY_CUDF_SOURCE_STRUCT);
  } else {
    opaque(plan, CUGEO_GEOMETRY_CUDF_SOURCE_OTHER);
  }
}

std::uint32_t family_mask(GeoArrowFamily family) noexcept {
  switch (family) {
    case GeoArrowFamily::point: return CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    case GeoArrowFamily::linestring: return CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING;
    case GeoArrowFamily::polygon: return CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON;
    case GeoArrowFamily::multipoint: return CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT;
    case GeoArrowFamily::multilinestring: return CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING;
    case GeoArrowFamily::multipolygon: return CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
    default: return 0;
  }
}

std::uint32_t axes(GeoArrowDimensions dimensions) noexcept {
  switch (dimensions) {
    case GeoArrowDimensions::xy: return CUGEO_GEOMETRY_CUDF_AXES_XY;
    case GeoArrowDimensions::xyz: return CUGEO_GEOMETRY_CUDF_AXES_XYZ;
    case GeoArrowDimensions::xym: return CUGEO_GEOMETRY_CUDF_AXES_XYM;
    case GeoArrowDimensions::xyzm: return CUGEO_GEOMETRY_CUDF_AXES_XYZM;
    default: return 0;
  }
}

static_assert(std::uint32_t(CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL) == std::uint32_t(cugeo::geometry::metadata::Crs::Null) &&
              std::uint32_t(CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT) == std::uint32_t(cugeo::geometry::metadata::Crs::Object) &&
              std::uint32_t(CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER) == std::uint32_t(cugeo::geometry::metadata::Crs::Other) &&
              std::uint32_t(CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR) == std::uint32_t(cugeo::geometry::metadata::Edges::Planar));

void declare_geometry(ColumnPlan& plan, cugeo::geometry::metadata::GeoArrowField const& facts,
                      std::uint32_t families, std::uint32_t dimensions,
                      std::uint32_t logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) {
  auto const geography = logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY;
  if (geography && facts.edges_declared && facts.edges == cugeo::geometry::metadata::Edges::Planar)
    refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, column_label(plan.meta.name) +
                                      " declares planar edges for geography");
  auto const edges = geography && !facts.edges_declared ? cugeo::geometry::metadata::Edges::Spherical : facts.edges;
  if (edges != (geography ? cugeo::geometry::metadata::Edges::Spherical : cugeo::geometry::metadata::Edges::Planar))
    refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, column_label(plan.meta.name) +
                                     " declares unsupported edge topology for its logical type");
  auto& meta = plan.meta;
  if (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) meta.logical_type = logical_type;
  meta.geometry = true;
  meta.geometry_encoding = "WKB";
  meta.geometry_family_mask = families;
  meta.geometry_axes = dimensions;
  meta.geometry_crs_state = static_cast<std::uint32_t>(facts.crs);
  meta.geometry_crs = facts.crs_json;
  meta.geometry_crs_format = facts.crs != cugeo::geometry::metadata::Crs::Object && facts.crs_type == "srid"
      ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_POSTGIS_SRID
      : facts.crs_json.empty() ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_NONE : CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON;
  meta.geometry_srid = canonical_postgis_srid(cugeo::geometry::metadata::postgisSrid(facts).value_or(0));
  meta.geometry_edges = static_cast<std::uint32_t>(edges);
  resolve_source_srid(meta);
  if (plan.declared == CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB)
    plan.srid_check = cugeo::geometry::metadata::epsgCode(facts.crs, facts.crs_json);
}

void declare_sql_geometry(ColumnPlan& plan, cugeo::geometry::metadata::GeoArrowField const& facts) {
  if (facts.crs != cugeo::geometry::metadata::Crs::Null && plan.meta.geometry_srid <= 0) return;
  plan.meta.geometry_encoding = plan.kind == Kind::geoarrow ? "GeoArrow" : "GeometryWKB";
}

ColumnPlan plan_column(ArrowSchema const& field, std::uint32_t declared) {
  ColumnPlan plan;
  plan.field = &field;
  plan.meta.name = field.name == nullptr ? std::string{} : std::string{field.name};
  plan.meta.nullable = (field.flags & ARROW_FLAG_NULLABLE) != 0;
  plan.declared = declared;
  std::string_view const format{field.format};
  auto const blob = arrow_metadata_blob(field.metadata);
  auto const extension = arrow_metadata_value(blob, "ARROW:extension:name");
  auto const logical_type = arrow_metadata_value(blob, "spatial-cudf.logical-type") == std::string_view{"geography"}
      ? CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY : CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
  cugeo::geometry::metadata::GeoArrowField facts;
  if (extension.has_value() && extension->starts_with("geoarrow.")) {
    auto const layout = recognize_geoarrow_layout(field, blob);
    if (!layout.has_value())
      refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " has no GeoArrow layout");
    try {
      facts = cugeo::geometry::metadata::parseGeoArrowMetadata(
          arrow_metadata_value(blob, "ARROW:extension:metadata").value_or(std::string_view{}));
    } catch (cugeo::geometry::metadata::Error const& error) {
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, column_label(plan.meta.name) +
                                         " has malformed GeoArrow metadata: " + error.what());
    }
    if (layout->family == GeoArrowFamily::wkb) {
      plan_format(plan, format);
      if (plan.kind != Kind::binary)
        refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " is geoarrow.wkb but not binary");
      if (plan.declared == 0)
        plan.declared = arrow_metadata_value(blob, "spatial-cudf.geometry-encoding") == std::string_view{"ewkb"}
            ? CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB : CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB;
      declare_geometry(plan, facts, 0, 0, logical_type);
      if (declared == 0) declare_sql_geometry(plan, facts);
    } else {
      if (declared != 0)
        refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, column_label(plan.meta.name) +
                                           " is native GeoArrow; it is not declared WKB or EWKB");
      plan.kind = Kind::geoarrow;
      plan.type = ::cudf::data_type{::cudf::type_id::STRING};
      plan.width = 4;
      plan.meta.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
      plan.meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
      declare_geometry(plan, facts, family_mask(layout->family), axes(layout->dimensions), logical_type);
      if (plan.meta.geometry_axes == CUGEO_GEOMETRY_CUDF_AXES_XY) declare_sql_geometry(plan, facts);
    }
  } else if (extension.has_value()) {
    opaque(plan, CUGEO_GEOMETRY_CUDF_SOURCE_OTHER);
  } else {
    plan_format(plan, format);
    auto const marker = arrow_metadata_value(blob, "spatial-cudf.geometry-encoding");
    if (plan.declared == 0 && plan.kind == Kind::binary && marker == std::string_view{"ewkb"})
      plan.declared = CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB;
    if (plan.declared != 0) {
      if (plan.kind != Kind::binary)
        refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
               column_label(plan.meta.name) + " is declared geometry but is not Arrow binary");
      declare_geometry(plan, facts, 0, 0, logical_type);
      plan.meta.geometry_crs_state = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE;
    }
  }
  if (auto const state = arrow_metadata_value(blob, "spatial-cudf.geometry-crs-state")) {
    if (*state != "absent" || !plan.meta.geometry || facts.crs != cugeo::geometry::metadata::Crs::Null)
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry CRS state contradicts the source declaration");
    plan.meta.geometry_crs_state = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE;
  }
  if (arrow_metadata_value(blob, "spatial-cudf.logical-type") == std::string_view{"geography"}) {
    if (!plan.meta.geometry)
      refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "geography requires explicit geometry storage");
    plan.meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY;
    declare_sql_geometry(plan, facts);
  }
  return plan;
}

// The canonical digest of the planned type, or an opaque column when the
// canonical types do not hold it (as a Parquet source describes it).
void finish_type(ColumnPlan& plan) {
  auto& meta = plan.meta;
  if (meta.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE && meta.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY &&
      !canonical_value_type_digest(meta.logical_type, meta.decimal_precision, meta.decimal_scale,
                                   meta.time_unit, meta.timestamp_adjusted_to_utc,
                                   meta.nullable ? 1u : 0u)) {
    if (meta.geometry)
      refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, column_label(meta.name) + " geometry has no canonical type");
    opaque(plan, meta.source_type);
  }
  meta.type_digest = source_type_digest(meta);
}

std::vector<ColumnPlan> plan_arrow_columns(
    ArrowSchema const& root, std::span<cugeo_geometry_cudf_arrow_geometry_declaration const> declarations) {
  if (root.format == nullptr || std::string_view{root.format} != "+s")
    refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "an Arrow source schema is a struct (format \"+s\") of columns");
  refuse_unsupported_layouts(root, "<root>", 0);
  std::vector<ColumnPlan> plans;
  plans.reserve(static_cast<std::size_t>(root.n_children));
  std::unordered_set<std::string_view> names;
  std::vector<bool> matched(declarations.size());
  for (std::int64_t index = 0; index < root.n_children; ++index) {
    auto const& field = *root.children[index];
    std::string_view const name = field.name == nullptr ? std::string_view{} : field.name;
    if (name.empty()) refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "an Arrow source column has no name");
    if (!names.insert(name).second)
      refuse(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, column_label(name) + " is named twice");
    std::uint32_t declared{};
    for (std::size_t at = 0; at < declarations.size(); ++at) {
      auto const& declaration = declarations[at];
      if (std::string_view{reinterpret_cast<char const*>(declaration.column_name.data),
                           declaration.column_name.size} != name)
        continue;
      if (matched[at]) refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, column_label(name) + " is declared twice");
      matched[at] = true;
      declared = declaration.encoding;
    }
    plans.push_back(plan_column(field, declared));
    finish_type(plans.back());
  }
  if (std::find(matched.begin(), matched.end(), false) != matched.end())
    refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "a geometry declaration names no Arrow source column");
  return plans;
}

// The buffers an Arrow array of `format` carries.
std::optional<std::int64_t> expected_buffers(Kind kind) noexcept {
  switch (kind) {
    case Kind::text:
    case Kind::binary: return 3;
    case Kind::fixed:
    case Kind::boolean:
    case Kind::decimal:
    case Kind::seconds:
    case Kind::nanoseconds: return 2;
    default: return std::nullopt;
  }
}

struct HostViewBuffers final {
  std::vector<std::int64_t> offsets;
  std::vector<std::uint8_t> chars;
};

arrow_import::BinaryViews host_views(ArrowArray const& array, std::int64_t offset) {
  auto const* records = static_cast<std::uint8_t const*>(array.buffers[1]);
  return {records ? records + offset * 16 : nullptr,
          static_cast<std::uint8_t const*>(array.buffers[0]), static_cast<std::uint64_t>(offset),
          array.buffers + 2, array.buffers[array.n_buffers - 1], array.n_buffers - 3};
}

std::vector<std::int64_t> host_view_offsets(ArrowArray const& array, std::int64_t offset,
                                            std::int64_t rows, std::string const& label) {
  auto const source = host_views(array, offset);
  std::vector<std::int64_t> offsets(static_cast<std::size_t>(rows) + 1);
  for (std::int64_t row = 0; row < rows; ++row) {
    auto const value = arrow_import::read_view(source, row);
    if (!value.valid)
      refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, label + " row " + std::to_string(row) + " has an invalid binary view");
    offsets[row + 1] = offsets[row] + value.size;
  }
  return offsets;
}

class Registration final {
 public:
  Registration(NativeContextState& native, std::uint32_t flags, bool private_ewkb)
      : native_(native),
        stream_(reinterpret_cast<cudaStream_t>(native.execution_stream())),
        resource_(native.input_resource()),
        copy_((flags & CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY) != 0),
        private_ewkb_{private_ewkb} {}

  ::cuda::stream_ref stream() const noexcept { return stream_; }
  rmm::device_async_resource_ref resource() const noexcept { return resource_; }

  bool check_device_pointer(void const* pointer, std::string_view column,
                            bool allow_host_metadata = false) const {
    if (pointer == nullptr) return false;
    CUcontext context{};
    int ordinal{-1};
    unsigned int memory_type{};
    unsigned int managed{};
    std::array<CUpointer_attribute, 4> attributes{
        CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
        CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_IS_MANAGED};
    std::array<void*, 4> values{&context, &ordinal, &memory_type, &managed};
    if (auto const queried =
            cuPointerGetAttributes(attributes.size(), attributes.data(), values.data(),
                                   reinterpret_cast<CUdeviceptr>(pointer));
        queried != CUDA_SUCCESS)
      refuse(cuda_status_class(queried, CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH),
             column_label(column) + " has an unreadable CUDA pointer");
    if (managed != 0)
      refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, column_label(column) +
                                       " is in CUDA managed memory, which registration does not "
                                       "read; copy it to device memory first");
    if (allow_host_metadata && (memory_type == 0 || memory_type == CU_MEMORYTYPE_HOST))
      return false;
    if (memory_type != CU_MEMORYTYPE_DEVICE)
      refuse(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
             column_label(column) + " of a CUDA batch is not in device memory");
    if (ordinal != native_.device_ordinal())
      refuse(CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, column_label(column) + " is on CUDA device " +
                                        std::to_string(ordinal) + ", not the session's device " +
                                        std::to_string(native_.device_ordinal()));
    if (context != nullptr && context != native_.cuda_context())
      refuse(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
             column_label(column) + " belongs to another CUDA context of the device");
    return true;
  }

  // Bytes [first, first + count) of a host or device buffer as an owned
  // device buffer.
  rmm::device_buffer copy_bytes(void const* source, std::uint64_t first, std::uint64_t count) {
    rmm::device_buffer output{static_cast<std::size_t>(count), stream_, resource_};
    if (count != 0)
      require_cuda(cudaMemcpyAsync(output.data(), static_cast<std::uint8_t const*>(source) + first,
                                   count, cudaMemcpyDefault, stream_.get()),
                   "copy Arrow buffer to the device");
    return output;
  }

  std::uint8_t const* keep(rmm::device_buffer buffer, SourceTableStorage& storage) {
    storage.owned_bytes += buffer_bytes(buffer);
    storage.buffers.push_back(std::move(buffer));
    return static_cast<std::uint8_t const*>(storage.buffers.back().data());
  }

  // The device column of `array` (logical offset `offset`, `rows` rows) of a
  // CUDA batch: its buffers in place, with the slice applied by address
  // where the layout allows.
  DeviceColumn cuda_column(ColumnPlan const& plan, ArrowArray const& array, std::int64_t offset,
                           ::cudf::size_type rows) const {
    DeviceColumn column{rows, window_null_count(array, offset, rows)};
    auto const buffer = [&](int index) { return static_cast<std::uint8_t const*>(array.buffers[index]); };
    column.validity = buffer(0);
    column.validity_bit = static_cast<std::uint64_t>(offset);
    switch (plan.kind) {
      case Kind::boolean:
        column.values = buffer(1);
        column.value_bit = static_cast<std::uint64_t>(offset);
        break;
      case Kind::text:
      case Kind::binary:
        if (plan.view_layout) {
          column.values = buffer(1) ? buffer(1) + offset * 16 : nullptr;
          column.array = &array;
          column.views = {column.values, column.validity, column.validity_bit, nullptr,
                           array.buffers[array.n_buffers - 1], array.n_buffers - 3};
          break;
        }
        column.offsets = rows == 0 && buffer(1) == nullptr ? nullptr : buffer(1) + offset * plan.width;
        column.chars = buffer(2);
        break;
      default:
        column.values = buffer(1) == nullptr ? nullptr : buffer(1) + offset * plan.width;
        break;
    }
    return column;
  }

  void check_cuda_column(ColumnPlan const& plan, DeviceColumn const& column) const {
    if (column.rows == 0) return;
    if (column.validity != nullptr) check_device_pointer(column.validity, plan.meta.name);
    check_device_pointer(column.values, plan.meta.name);
    if (plan.view_layout) {
      if (column.values == nullptr)
        refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " has no views buffer");
      for (std::int64_t at = 2; at < column.array->n_buffers - 1; ++at)
        check_device_pointer(column.array->buffers[at], plan.meta.name);
      return;
    }
    check_device_pointer(column.offsets, plan.meta.name);
    check_device_pointer(column.chars, plan.meta.name);
    if (column.offsets == nullptr && (plan.kind == Kind::text || plan.kind == Kind::binary))
      refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " has no offsets buffer");
    if (column.values == nullptr && column.offsets == nullptr && plan.kind != Kind::geoarrow)
      refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " has no values buffer");
  }

  void prepare_views(ColumnPlan const& plan, DeviceColumn& column, SourceTableStorage& staging) {
    column.view_offsets = rmm::device_buffer{(static_cast<std::size_t>(column.rows) + 1) * 8,
                                              stream_, resource_};
    column.offsets = column.view_offsets.data();
    auto const bytes = static_cast<std::uint64_t>(column.views.buffer_count) * sizeof(void*);
    column.views.buffers = reinterpret_cast<void const* const*>(
        keep(copy_bytes(column.array->buffers + 2, 0, bytes), staging));
    if (column.rows != 0 && column.views.sizes != nullptr &&
        !check_device_pointer(column.views.sizes, plan.meta.name, true)) {
      auto const size_bytes = static_cast<std::uint64_t>(column.views.buffer_count) * sizeof(std::int64_t);
      column.views.sizes = keep(copy_bytes(column.views.sizes, 0, size_bytes), staging);
    }
  }

  // The device column of `array` of a CPU batch: the bytes its rows use,
  // uploaded into `staging`.
  DeviceColumn host_column(ColumnPlan const& plan, ArrowArray const& array, std::int64_t offset,
                           ::cudf::size_type rows, SourceTableStorage& staging,
                           std::deque<HostViewBuffers>& host_staging) {
    DeviceColumn column{rows, window_null_count(array, offset, rows)};
    auto const buffer = [&](int index) { return static_cast<std::uint8_t const*>(array.buffers[index]); };
    auto const bit_bytes = [&](std::uint64_t first_bit) {
      return (first_bit % 8 + static_cast<std::uint64_t>(rows) + 7) / 8;
    };
    auto const first_bit = static_cast<std::uint64_t>(offset);
    if (rows != 0 && buffer(0) != nullptr) {
      column.validity = keep(copy_bytes(buffer(0), first_bit / 8, bit_bytes(first_bit)), staging);
      column.validity_bit = first_bit % 8;
    }
    if (rows == 0) return column;
    if (plan.view_layout) {
      auto const source = host_views(array, offset);
      auto& host = host_staging.emplace_back();
      host.offsets.resize(static_cast<std::size_t>(rows) + 1);
      for (::cudf::size_type row = 0; row < rows; ++row) {
        auto const value = arrow_import::read_view(source, row);
        if (!value.valid)
          refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " row " + std::to_string(row) +
                                          " has an invalid binary view");
        host.offsets[row + 1] = host.offsets[row] + value.size;
      }
      host.chars.resize(static_cast<std::size_t>(host.offsets.back()));
      for (::cudf::size_type row = 0; row < rows; ++row) {
        auto const value = arrow_import::read_view(source, row);
        if (value.size != 0)
          std::memcpy(host.chars.data() + host.offsets[row], value.data,
                       static_cast<std::size_t>(value.size));
      }
      column.offsets = keep(copy_bytes(host.offsets.data(), 0, host.offsets.size() * 8), staging);
      column.chars = keep(copy_bytes(host.chars.data(), 0, host.chars.size()), staging);
      return column;
    }
    switch (plan.kind) {
      case Kind::boolean:
        if (buffer(1) == nullptr)
          refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " has no values buffer");
        column.values = keep(copy_bytes(buffer(1), first_bit / 8, bit_bytes(first_bit)), staging);
        column.value_bit = first_bit % 8;
        break;
      case Kind::text:
      case Kind::binary: {
        if (buffer(1) == nullptr)
          refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " has no offsets buffer");
        auto const [first, last] =
            host_offsets_window(buffer(1), plan.width, offset, rows, column_label(plan.meta.name));
        if (last > first && buffer(2) == nullptr)
          refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " has no data buffer");
        column.offsets = keep(copy_bytes(buffer(1), static_cast<std::uint64_t>(offset) * plan.width,
                                         static_cast<std::uint64_t>(rows + 1) * plan.width),
                              staging);
        column.chars = keep(copy_bytes(buffer(2), static_cast<std::uint64_t>(first),
                                       static_cast<std::uint64_t>(last - first)),
                            staging);
        column.chars_base = first;
        break;
      }
      default:
        if (buffer(1) == nullptr)
          refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " has no values buffer");
        column.values = keep(copy_bytes(buffer(1), static_cast<std::uint64_t>(offset) * plan.width,
                                        static_cast<std::uint64_t>(rows) * plan.width),
                             staging);
        break;
    }
    return column;
  }

  // Enqueues the facts of one batch's `columns` and the derivation of
  // `windows`, the records of its CUDA GeoArrow trees (derive_windows), into
  // one device array and reads it back: the batch's one sizing read.
  BatchFacts survey(std::span<ColumnPlan const> plans, std::span<DeviceColumn const> columns,
                    std::span<std::int64_t const> windows) {
    BatchFacts facts;
    facts.host.assign(plans.size() * BatchFacts::kSlots, 0);
    for (std::size_t column = 0; column < plans.size(); ++column)
      std::copy(kNoFacts.begin(), kNoFacts.end(),
                facts.host.begin() + static_cast<std::ptrdiff_t>(column * BatchFacts::kSlots));
    facts.windows = facts.host.size();
    facts.host.insert(facts.host.end(), windows.begin(), windows.end());
    facts.masks.resize(plans.size());
    auto const bytes = facts.host.size() * sizeof(std::int64_t);
    facts.device = rmm::device_buffer{bytes, stream_, resource_};
    if (bytes == 0) return facts;
    require_cuda(cudaMemcpyAsync(facts.device.data(), facts.host.data(), bytes,
                                 cudaMemcpyHostToDevice, stream_.get()),
                 "initialize an Arrow batch's facts");
    auto const nodes = windows.size() / arrow_import::window::kWords;
    arrow_import::derive_windows(static_cast<std::int64_t*>(facts.device.data()) + facts.windows,
                                 static_cast<std::int64_t>(nodes), stream_);
    for (std::size_t index = 0; index < plans.size(); ++index) {
      auto const& plan = plans[index];
      auto const& column = columns[index];
      if (has_unrepresented_storage(plan.kind) || plan.kind == Kind::geoarrow || column.rows == 0)
        continue;
      auto* slots = facts.slots(index);
      if (column.validity != nullptr)
        facts.masks[index] =
            arrow_import::copy_validity(column.validity, column.validity_bit, column.rows,
                                        slots + BatchFacts::kNulls, stream_, resource_);
      if (plan.view_layout && column.array != nullptr) {
        arrow_import::view_offsets(column.views, column.rows,
                                   const_cast<std::int64_t*>(static_cast<std::int64_t const*>(column.offsets)),
                                   slots + BatchFacts::kLast, slots + BatchFacts::kFailure,
                                   stream_, resource_);
      } else if (plan.kind == Kind::text || plan.kind == Kind::binary)
        arrow_import::offsets_extent(column.offsets, plan.width, column.rows,
                                     slots + BatchFacts::kFirst, stream_, resource_);
    }
    require_cuda(cudaMemcpyAsync(facts.host.data(), facts.device.data(), bytes,
                                 cudaMemcpyDeviceToHost, stream_.get()),
                 "read an Arrow batch's facts");
    require_cuda(cudaStreamSynchronize(stream_.get()), "read an Arrow batch's facts");
    release_exports();
    return facts;
  }

  // Waits for the batch's work and reads its failure words once, then
  // releases the exports of earlier batches; the first column, in schema
  // order, with a failing row is refused. The batch's GeoArrow exports stay
  // held for geoarrow.
  void finish(std::span<ColumnPlan const> plans, BatchFacts& facts) {
    auto const bytes = facts.host.size() * sizeof(std::int64_t);
    if (bytes != 0)
      require_cuda(cudaMemcpyAsync(facts.host.data(), facts.device.data(), bytes,
                                   cudaMemcpyDeviceToHost, stream_.get()),
                   "complete an Arrow batch");
    require_cuda(cudaStreamSynchronize(stream_.get()), "complete an Arrow batch");
    release_exports();
    for (std::size_t index = 0; index < plans.size(); ++index) {
      auto const* words = facts.facts(index);
      raise_stream_failure(words[BatchFacts::kImport], [](cugeo_geometry_cuda_status status) {
        return map_geometry_decode_status(status, 0);
      }, "CugeoGeometryCuda GeoArrow import");
      raise_stream_failure(words[BatchFacts::kOutcome + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE],
                           map_geometry_export_status, "CugeoGeometryCuda geometry export");
      auto const row = words[BatchFacts::kFailure];
      if (row == arrow_import::kNoRow) continue;
      auto const& plan = plans[index];
      refuse(plan.kind == Kind::seconds ? CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE
                                        : CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE,
             column_label(plan.meta.name) + " row " + std::to_string(row) +
                 (plan.kind == Kind::seconds ? " is out of range in milliseconds"
                  : plan.type.id() == ::cudf::type_id::DECIMAL128 ? " does not fit DECIMAL128"
                                                                : " does not fit DECIMAL64"));
    }
  }

  // The validity of `column` as its owned mask, or none when no row is null.
  std::pair<::cudf::bitmask_type const*, ::cudf::size_type> validity(
      ColumnPlan const& plan, DeviceColumn const& column, std::int64_t const* facts,
      rmm::device_buffer& mask, SourceTableStorage& storage) {
    if (column.validity == nullptr || column.rows == 0) {
      if (column.null_count > 0)
        refuse(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
               column_label(plan.meta.name) + " counts nulls without a validity bitmap");
      return {nullptr, 0};
    }
    auto const nulls = facts[BatchFacts::kNulls];
    if (column.null_count >= 0 && column.null_count != nulls)
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
             column_label(plan.meta.name) + " null count differs from its validity bitmap");
    if (nulls == 0) return {nullptr, 0};
    if (!plan.meta.nullable)
      refuse(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
             column_label(plan.meta.name) + " is not nullable but holds nulls");
    return {reinterpret_cast<::cudf::bitmask_type const*>(keep(std::move(mask), storage)),
            static_cast<::cudf::size_type>(nulls)};
  }

  // A STRING view over offsets starting at zero: the column's own offsets
  // when they start at zero and, for a view `published` as the table's
  // column, have the width text_offsets_width gives its bytes and are aligned
  // to it, else an owned rebased copy. An unpublished view is read only by
  // assemble, which reads either width unaligned and picks the column's
  // width, so it keeps the column's width.
  Published text(ColumnPlan const& plan, DeviceColumn const& column, std::int64_t const* facts,
                 std::pair<::cudf::bitmask_type const*, ::cudf::size_type> mask, bool published,
                 SourceTableStorage& storage) {
    using ::cudf::type_id;
    if (column.rows == 0) {
      auto zero = rmm::device_buffer{sizeof(std::int32_t), stream_, resource_};
      require_cuda(cudaMemsetAsync(zero.data(), 0, sizeof(std::int32_t), stream_.get()),
                   "zero-row offsets");
      auto const* offsets = keep(std::move(zero), storage);
      return {::cudf::column_view{::cudf::data_type{type_id::STRING}, 0, nullptr, nullptr, 0, 0,
                                {::cudf::column_view{::cudf::data_type{type_id::INT32}, 1, offsets,
                                                   nullptr, 0}}},
              nullptr};
    }
    auto const first = facts[BatchFacts::kFirst];
    auto const last = facts[BatchFacts::kLast];
    if (facts[BatchFacts::kStep] != arrow_import::kNoRow || first < 0 || last < first)
      refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " has decreasing offsets");
    auto const bytes = last - first;
    if (bytes > 0 && column.chars == nullptr)
      refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " has no data buffer");
    auto const offset_type = published ? text_offsets_width(bytes)
                             : plan.width == 4 ? type_id::INT32
                                               : type_id::INT64;
    auto const narrow = offset_type == type_id::INT32;
    void const* offsets = column.offsets;
    if (first != 0 || plan.width != (narrow ? 4 : 8) ||
        (published && !arrow_import::offsets_aligned(column.offsets, plan.width)))
      offsets = keep(arrow_import::rebase_offsets(column.offsets, plan.width, column.rows, first,
                                                  narrow, stream_, resource_),
                     storage);
    auto const* chars = column.chars + (first - column.chars_base);
    return {::cudf::column_view{::cudf::data_type{type_id::STRING}, column.rows, chars, mask.first,
                              mask.second, 0,
                              {::cudf::column_view{::cudf::data_type{offset_type}, column.rows + 1,
                                                 offsets, nullptr, 0}}},
            nullptr, bytes};
  }

  // `column` normalized from its batch facts: enqueued, with its value range
  // failure written to the device word `failure`. A GeoArrow column of no
  // rows is the empty WKB column, without a CugeoGeometryCuda call; one with rows
  // is enqueue_geoarrow's. `published`: the view is the table's column, not a
  // piece for assemble.
  Published normalize(ColumnPlan const& plan, DeviceColumn& column,
                      std::int64_t const* facts, rmm::device_buffer& owned_mask,
                      std::int64_t* failure, bool published, SourceTableStorage& storage) {
    using ::cudf::type_id;
    if (plan.kind == Kind::geoarrow && column.rows != 0)
      refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoArrow column normalization");
    auto const mask = validity(plan, column, facts, owned_mask, storage);
    if (plan.kind == Kind::geoarrow) return text(plan, column, facts, mask, published, storage);
    auto const rows = column.rows;
    switch (plan.kind) {
      case Kind::boolean: {
        auto values = rows == 0 ? rmm::device_buffer{0, stream_, resource_}
                                : arrow_import::unpack_booleans(column.values, column.value_bit,
                                                                rows, stream_, resource_);
        return {::cudf::column_view{plan.type, rows, keep(std::move(values), storage), mask.first,
                                  mask.second},
                nullptr};
      }
      case Kind::text:
      case Kind::binary: {
        if (!plan.view_layout || column.array == nullptr || rows == 0)
          return text(plan, column, facts, mask, published, storage);
        auto const row = facts[BatchFacts::kFailure];
        if (row != arrow_import::kNoRow)
          refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plan.meta.name) + " row " + std::to_string(row) +
                                          " has an invalid binary view");
        auto const bytes = facts[BatchFacts::kLast];
        auto const width = published ? text_offsets_width(bytes) : type_id::INT64;
        auto const* offsets = width == type_id::INT64
                                  ? keep(std::move(column.view_offsets), storage)
                                  : keep(arrow_import::rebase_offsets(column.offsets, 8, rows, 0,
                                                                      true, stream_, resource_),
                                         storage);
        auto* chars = const_cast<std::uint8_t*>(keep(
            rmm::device_buffer{static_cast<std::size_t>(bytes), stream_, resource_}, storage));
        arrow_import::copy_views(column.views, rows, static_cast<std::int64_t const*>(column.offsets),
                                 chars, stream_);
        return {::cudf::column_view{plan.type, rows, chars, mask.first, mask.second, 0,
                   {::cudf::column_view{::cudf::data_type{width}, rows + 1, offsets, nullptr, 0}}},
                nullptr, bytes};
      }
      case Kind::decimal:
        if (auto const stored = static_cast<int>(::cudf::size_of(plan.type)); plan.width != stored) {
          rmm::device_buffer values{static_cast<std::size_t>(rows) * stored, stream_, resource_};
          arrow_import::resize_integers(column.values, plan.width, rows, mask.first, values.data(),
                                        stored, failure, stream_, resource_);
          return {::cudf::column_view{plan.type, rows, keep(std::move(values), storage), mask.first,
                                    mask.second},
                  nullptr};
        }
        [[fallthrough]];
      case Kind::fixed: {
        auto const* values = column.values;
        if (rows != 0 && reinterpret_cast<std::uintptr_t>(values) % plan.width != 0)
          values = keep(copy_bytes(values, 0, static_cast<std::uint64_t>(rows) * plan.width), storage);
        return {::cudf::column_view{plan.type, rows, rows == 0 ? nullptr : values, mask.first,
                                  mask.second},
                nullptr};
      }
      case Kind::seconds: {
        rmm::device_buffer values{static_cast<std::size_t>(rows) * 8, stream_, resource_};
        if (rows != 0) {
          auto const* input = column.values;
          if (reinterpret_cast<std::uintptr_t>(input) % 8 != 0)
            input = keep(copy_bytes(input, 0, static_cast<std::uint64_t>(rows) * 8), storage);
          arrow_import::scale_by_thousand(reinterpret_cast<std::int64_t const*>(input), rows,
                                          mask.first, static_cast<std::int64_t*>(values.data()),
                                          failure, stream_, resource_);
        }
        return {::cudf::column_view{plan.type, rows, keep(std::move(values), storage), mask.first,
                                  mask.second},
                nullptr};
      }
      case Kind::nanoseconds: {
        auto const* input = column.values;
        if (rows != 0 && reinterpret_cast<std::uintptr_t>(input) % 8 != 0)
          input = keep(copy_bytes(input, 0, static_cast<std::uint64_t>(rows) * 8), storage);
        auto rounded = round_nanoseconds_to_microseconds(
            ::cudf::column_view{::cudf::data_type{type_id::TIMESTAMP_NANOSECONDS}, rows,
                              rows == 0 ? nullptr : input, nullptr, 0},
            stream_, resource_);
        auto contents = rounded->release();
        storage.owned_bytes += buffer_bytes(*contents.data);
        storage.buffers.push_back(std::move(*contents.data));
        return {::cudf::column_view{plan.type, rows,
                                  rows == 0 ? nullptr : storage.buffers.back().data(), mask.first,
                                  mask.second},
                nullptr};
      }
      default: refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Arrow column normalization");
    }
  }

 private:
  // A batch's WKB export of one GeoArrow column: its buffers, in the export
  // or, once moved, in an owned copy of what the export wrote.
  struct PendingWkb final {
    std::size_t index{};
    cugeo::geometry::cudf_interop::geometry_export exported;
    std::int64_t rows{};
    std::array<void const*, 3> buffers{};
    rmm::device_buffer moved;
  };

  // Raises a nonzero failure word of a stream-ordered CugeoGeometryCuda call as
  // StatusError, classified by `map`.
  template <class Map>
  static void raise_stream_failure(std::int64_t word, Map map, char const* fallback) {
    if (word == 0) return;
    cugeo_geometry_cuda_diagnostic diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto const status = cugeo_geometry_cuda_stream_failure_status(static_cast<std::uint64_t>(word), &diagnostic);
    throw StatusError(map(status), spatial_diagnostic_message(diagnostic, fallback));
  }

  // Runs call; when CugeoGeometryCuda refuses it for capacity while the registration
  // holds exports, copies what each pending export wrote out of the
  // CugeoGeometryCuda budget, waits for the stream once, releases every export and
  // runs call once more. A batch within the budget pays no wait here.
  template <class Call>
  decltype(auto) within_budget(Call&& call) {
    try {
      return call();
    } catch (StatusError const& error) {
      if (error.status() != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED || (pending_.empty() && retired_.empty()))
        throw;
    }
    for (auto& pending : pending_) {
      if (!pending->moved.is_empty()) continue;
      auto const written = pending->exported.written_wkb();
      std::array<std::size_t, 3> at{};
      std::size_t bytes{};
      for (std::size_t buffer = 0; buffer < at.size(); ++buffer) {
        at[buffer] = bytes;
        bytes += rmm::align_up(static_cast<std::size_t>(written.buffers[buffer].bytes),
                               rmm::CUDA_ALLOCATION_ALIGNMENT);
      }
      if (bytes == 0) continue;
      pending->moved = rmm::device_buffer{bytes, stream_, resource_};
      std::array<arrow_import::CopySpan, 3> spans{};
      for (std::size_t buffer = 0; buffer < spans.size(); ++buffer) {
        auto const& span = written.buffers[buffer];
        auto* const target = static_cast<std::byte*>(pending->moved.data()) + at[buffer];
        spans[buffer] = {span.data, target, span.bytes, span.written};
        pending->buffers[buffer] = target;
      }
      arrow_import::copy_spans(spans, written.failure, stream_);
    }
    require_cuda(cudaStreamSynchronize(stream_.get()), "release an Arrow batch's GeoArrow exports");
    release_exports();
    for (auto& pending : pending_) pending->exported.reset();
    return call();
  }

 public:
  // Enqueues the CugeoGeometryCuda import of native GeoArrow `column` (index
  // `index` of the batch), ordered after the stream's copies of its buffers,
  // and its WKB export with Int64 offsets, both stream-ordered: no host
  // wait. Their failure words, the NULL count and the payload bytes land in
  // `slots`, the column's batch facts, read by finish; geoarrow then copies
  // the export into an owned column.
  void enqueue_geoarrow(std::size_t index, ColumnPlan const& plan, DeviceColumn const& column,
                        std::int64_t* slots) {
    native_.refuse_on_input_stream("GeoArrow import");
    auto* spatial = native_.spatial_context();
    if (spatial == nullptr)
      refuse(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, column_label(plan.meta.name) + " needs CugeoGeometryCuda");
    auto const version = next_identity();
    ArrowDeviceArray device{};
    device.array = *column.array;
    device.device_id = native_.device_ordinal();
    device.device_type = ARROW_DEVICE_CUDA;
    cugeo_geometry_cuda_cuda_geoarrow_desc descriptor = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geoarrow_desc);
    descriptor.kind = CUGEO_GEOMETRY_CUDA_ANY;
    auto schema = *plan.field;
    std::string storage_metadata;
    if (plan.meta.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) {
      auto const extension = arrow_metadata_value(arrow_metadata_blob(schema.metadata), "ARROW:extension:name");
      if (!extension.has_value()) refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "admitted GeoArrow storage extension");
      storage_metadata = geoarrow_storage_metadata(*extension);
      schema.metadata = storage_metadata.data();
    }
    descriptor.schema = &schema;
    descriptor.array = &device;
    descriptor.identity = {};
    descriptor.identity.hi = version.hi;
    descriptor.identity.lo = version.lo;
    descriptor.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    descriptor.identity.srid = 0;
    auto* const import_failure = reinterpret_cast<std::uint64_t*>(slots + BatchFacts::kImport);
    auto* geometry = within_budget([&] {
      return import_geoarrow_descriptor(spatial, descriptor, stream_, import_failure);
    });
    struct Release final {
      cugeo_geometry_cuda_geometry* value;
      ~Release() { cugeo_geometry_cuda_geometry_release(value); }
    } release{geometry};
    auto* const outcome = reinterpret_cast<std::uint64_t*>(slots + BatchFacts::kOutcome);
    auto pending = std::make_unique<PendingWkb>();
    pending->index = index;
    within_budget([&] {
      cugeo_geometry_cuda_diagnostic diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      auto const status = pending->exported.enqueue_wkb(
          spatial, geometry, (private_ewkb_ || plan.meta.geometry_axes == CUGEO_GEOMETRY_CUDF_AXES_XY)
              ? std::uint32_t{CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB} : 0u, 0,
          static_cast<std::uint64_t>(column.rows), reinterpret_cast<CUstream>(stream_.get()),
          outcome, {}, &diagnostic);
      if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) raise_geometry_export_failure(status, diagnostic);
    });
    auto const& array = pending->exported.array();
    pending->rows = array.length;
    for (std::size_t buffer = 0; buffer < pending->buffers.size(); ++buffer)
      pending->buffers[buffer] = array.buffers[buffer];
    pending_.push_back(std::move(pending));
  }

  // The owned WKB column of the batch's GeoArrow column `index`, copied
  // out of its export once finish has read `facts`, the column's batch facts.
  // The export is released after the next wait, which completes the copy.
  Published geoarrow(std::size_t index, std::int64_t const* facts) {
    auto const held = std::find_if(pending_.begin(), pending_.end(),
                                   [&](auto const& pending) { return pending->index == index; });
    if (held == pending_.end()) refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoArrow export");
    auto const nulls = facts[BatchFacts::kOutcome + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT];
    auto const payload = facts[BatchFacts::kOutcome + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES];
    auto const& pending = **held;
    if (nulls < 0 || nulls > pending.rows || payload < 0)
      refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoArrow export outcome");
    ArrowArray array{};
    array.length = pending.rows;
    array.null_count = nulls;
    array.n_buffers = static_cast<std::int64_t>(pending.buffers.size());
    array.buffers = const_cast<void const**>(pending.buffers.data());
    arrow_import::Piece const piece{
        cugeo::geometry::cudf_interop::export_wkb_view(array, ::cudf::type_id::INT64), payload};
    auto owned = arrow_import::assemble(piece.view.type(), {&piece, 1}, stream_, resource_);
    retired_.push_back(std::move(*held));
    pending_.erase(held);
    auto const view = owned->view();
    return {view, std::move(owned), payload};
  }

  // Releases the exports geoarrow copied, once a wait for the stream has
  // completed the copies: export storage is freed without stream ordering.
  void release_exports() noexcept { retired_.clear(); }

  // Releases every export held, those geoarrow has not copied included, once
  // the stream has passed every read of them: after a failed batch.
  void abandon_exports() {
    require_cuda(cudaStreamSynchronize(stream_.get()), "abandon an Arrow batch's GeoArrow exports");
    pending_.clear();
    retired_.clear();
  }

  bool copy() const noexcept { return copy_; }
  NativeContextState& native() const noexcept { return native_; }

 private:
  NativeContextState& native_;
  ::cuda::stream_ref stream_;
  rmm::device_async_resource_ref resource_;
  bool copy_{};
  bool private_ewkb_{};
  // The exports of the current batch, until geoarrow copies them.
  std::vector<std::unique_ptr<PendingWkb>> pending_;
  // Exports whose copies are enqueued, until a wait completes them.
  std::vector<std::unique_ptr<PendingWkb>> retired_;
};

// The ordered import copies this tree inline. CUDA coordinate windows stay
// borrowed through import completion; transformed buffers belong to staging.
struct MirrorNode final {
  ArrowArray array{};
  std::vector<void const*> buffers;
  std::vector<std::unique_ptr<MirrorNode>> children;
  std::vector<ArrowArray*> child_pointers;
};

void mirror_release(ArrowArray*) noexcept {}

// The layout of one GeoArrow array node: a list with its offset width, a
// fixed-size list with its size, a coordinate array or a struct.
struct NodeLayout final {
  bool list{};
  int width{};
  std::int64_t fixed_size{};
};

// Checks the structure of elements [first, first + count) of `array`
// against `schema` at nesting `depth`: buffer and child counts, child
// pointers, format and extent. A mismatch is CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH.
NodeLayout check_node(ArrowSchema const& schema, ArrowArray const& array, std::int64_t first,
                      std::int64_t count, int depth) {
  if (depth > 8) refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow nesting");
  std::string_view const format{schema.format};
  if (array.n_buffers < 1 || array.buffers == nullptr)
    refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow array buffers");
  if (array.n_children != schema.n_children || (array.n_children > 0 && array.children == nullptr))
    refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow array children");
  for (std::int64_t child = 0; child < array.n_children; ++child)
    if (array.children[child] == nullptr) refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow array child");
  NodeLayout layout;
  layout.list = format == "+l" || format == "+L";
  layout.width = format == "+l" ? 4 : 8;
  if (layout.list) {
    if (array.n_buffers != 2) refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow list buffers");
  } else if (format == "g") {
    if (array.n_buffers != 2) refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow coordinate buffers");
  } else if (format.starts_with("+w:")) {
    auto const size = parse_int(format.substr(3));
    if (!size.has_value() || *size <= 0) refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow fixed-size list");
    layout.fixed_size = *size;
  } else if (format != "+s") {
    refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow array format");
  }
  if (((layout.list || layout.fixed_size > 0) && array.n_children != 1) ||
      (format == "g" && array.n_children != 0))
    refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow array children");
  if (!arrow_import::window_fits(array.offset, array.length, first, count, layout.fixed_size))
    refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow array is shorter than its parent's elements or past "
                                "the addressable extent");
  return layout;
}

// Checks the structure of elements [first, first + count) of `array`,
// counted from its logical start, and of each child whole. With `records`,
// also checks a CUDA batch's buffer pointers and appends each node's record
// for derive_windows in preorder, the parent's record index `parent` (-1 at
// the root). Reads no buffer and builds no mirror.
void check_tree(Registration& registration, ArrowSchema const& schema, ArrowArray const& array,
                std::int64_t first, std::int64_t count, std::vector<std::int64_t>* records,
                std::int64_t parent, int depth) {
  namespace window = arrow_import::window;
  auto const [list, width, fixed_size] = check_node(schema, array, first, count, depth);
  std::int64_t index = -1;
  if (records != nullptr) {
    auto const* name = schema.name == nullptr ? "" : schema.name;
    for (std::int64_t buffer = 0; buffer < array.n_buffers; ++buffer) {
      // Empty coordinate and validity buffers have no readable extent; their
      // pointers may designate the end of the producer's allocation.
      if (array.length == 0 && (buffer == 0 || !list)) continue;
      registration.check_device_pointer(array.buffers[buffer], name);
    }
    index = static_cast<std::int64_t>(records->size() / window::kWords);
    std::array<std::int64_t, window::kWords> record{};
    record[window::kParent] = parent;
    record[window::kWidth] = list ? width : 0;
    record[window::kFixedSize] = fixed_size;
    record[window::kOffsets] =
        list ? static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(array.buffers[1])) : 0;
    record[window::kOffset] = array.offset;
    record[window::kLength] = array.length;
    record[window::kFirst] = first;
    record[window::kCount] = count;
    records->insert(records->end(), record.begin(), record.end());
  }
  for (std::int64_t child = 0; child < array.n_children; ++child)
    check_tree(registration, *schema.children[child], *array.children[child], 0,
               array.children[child]->length, records, index, depth + 1);
}

// One copy walk of a GeoArrow array tree. `next` is the record index of the
// next node in preorder; a CUDA batch reads its list windows from `derived`,
// its check_tree records once derive_windows has run on them.
struct MirrorWalk final {
  Registration& registration;
  SourceTableStorage& staging;
  bool host;
  std::span<std::int64_t const> derived{};
  std::size_t next{};
};

// The mirror of elements [first, first + count) of `array`, counted from its
// logical start, holding only the bytes those elements use: the validity
// bitmap shifted to bit 0, list offsets rebased to the child range they
// address, coordinates, and of each child the range its parent's elements
// use; every mirror node has offset 0. A host batch reads each list's end
// offsets on the host and uploads the bytes before shifting or rebasing
// them; a CUDA batch reads its derived windows and shifts and rebases from
// the source buffers. A window of no elements reads no buffer.
std::unique_ptr<MirrorNode> mirror(MirrorWalk& walk, ArrowSchema const& schema,
                                   ArrowArray const& array, std::int64_t first, std::int64_t count,
                                   int depth) {
  namespace window = arrow_import::window;
  auto const [list, width, fixed_size] = check_node(schema, array, first, count, depth);
  std::string_view const format{schema.format};
  auto const index = walk.next++;
  auto const start = array.offset + first;
  auto& registration = walk.registration;
  auto node = std::make_unique<MirrorNode>();
  node->array = array;
  node->array.release = mirror_release;
  node->array.private_data = nullptr;
  node->array.dictionary = nullptr;
  node->array.offset = 0;
  node->array.length = count;
  node->array.null_count = window_null_count(array, start, count);
  node->buffers.assign(static_cast<std::size_t>(array.n_buffers), nullptr);
  auto const source = [&](int slot) {
    return static_cast<std::uint8_t const*>(array.buffers[slot]);
  };
  if (!walk.host && walk.derived[index * window::kWords + window::kUsable] != 1)
    refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoArrow window derivation");
  if (count != 0 && source(0) != nullptr) {
    auto const bit = static_cast<std::uint64_t>(start % 8);
    auto const byte = static_cast<std::uint64_t>(start / 8);
    rmm::device_buffer bits;
    if (bit == 0) {
      bits = registration.copy_bytes(source(0), byte, (static_cast<std::uint64_t>(count) + 7) / 8);
    } else if (walk.host) {
      auto const staged = registration.copy_bytes(source(0), byte,
                                                  (bit + static_cast<std::uint64_t>(count) + 7) / 8);
      bits = arrow_import::shift_bits(static_cast<std::uint8_t const*>(staged.data()), bit, count,
                                      registration.stream(), registration.resource());
    } else {
      bits = arrow_import::shift_bits(source(0) + byte, bit, count, registration.stream(),
                                      registration.resource());
    }
    node->buffers[0] = registration.keep(std::move(bits), walk.staging);
  }
  // The window of every child, counted from its logical start.
  std::pair<std::int64_t, std::int64_t> child_window{0, 0};
  if (list) {
    std::int64_t begin = 0;
    std::int64_t end = 0;
    if (count != 0) {
      if (source(1) == nullptr) refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow list offsets");
      if (walk.host) {
        std::tie(begin, end) = host_offsets_window(source(1), width, start, count, "GeoArrow list");
      } else {
        auto const* child = walk.derived.data() + (index + 1) * window::kWords;
        begin = child[window::kFirst];
        if (begin < 0) refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow list has negative offsets");
        if (child[window::kCount] < 0)
          refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow list has decreasing offsets");
        end = begin + child[window::kCount];
      }
      auto const byte = static_cast<std::uint64_t>(start) * width;
      auto const bytes = static_cast<std::uint64_t>(count + 1) * width;
      rmm::device_buffer offsets;
      if (begin == 0) {
        offsets = registration.copy_bytes(source(1), byte, bytes);
      } else if (walk.host) {
        auto const staged = registration.copy_bytes(source(1), byte, bytes);
        offsets = arrow_import::rebase_offsets(staged.data(), width, count, begin, width == 4,
                                               registration.stream(), registration.resource());
      } else {
        offsets = arrow_import::rebase_offsets(source(1) + byte, width, count, begin, width == 4,
                                               registration.stream(), registration.resource());
      }
      node->buffers[1] = registration.keep(std::move(offsets), walk.staging);
    }
    child_window = {begin, end - begin};
  } else if (format == "g") {
    if (count != 0) {
      if (source(1) == nullptr) refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow coordinate values");
      auto const byte = static_cast<std::uint64_t>(start) * 8;
      if (walk.host) {
        node->buffers[1] = registration.keep(
            registration.copy_bytes(source(1), byte, static_cast<std::uint64_t>(count) * 8),
            walk.staging);
      } else {
        // NULL coordinate payload is unspecified; only the importer may read
        // coordinates under the geometry's validity and nesting rules.
        node->buffers[1] = source(1) + byte;
      }
    }
  } else {
    auto const scale = fixed_size > 0 ? fixed_size : 1;
    child_window = {start * scale, count * scale};
  }
  node->array.buffers = node->buffers.data();
  node->children.reserve(static_cast<std::size_t>(array.n_children));
  node->child_pointers.reserve(static_cast<std::size_t>(array.n_children));
  for (std::int64_t child = 0; child < array.n_children; ++child) {
    node->children.push_back(mirror(walk, *schema.children[child], *array.children[child],
                                    child_window.first, child_window.second, depth + 1));
    node->child_pointers.push_back(&node->children.back()->array);
  }
  node->array.children = node->child_pointers.empty() ? nullptr : node->child_pointers.data();
  return node;
}

// The bytes the mirror of elements [first, first + count) of a host `array`
// uploads, read as mirror reads the host offsets. A buffer mirror refuses
// as missing counts nothing here.
std::uint64_t mirror_bytes(ArrowSchema const& schema, ArrowArray const& array, std::int64_t first,
                           std::int64_t count, int depth) {
  auto const [list, width, fixed_size] = check_node(schema, array, first, count, depth);
  if (count == 0) return 0;
  auto const start = array.offset + first;
  auto const* const* buffers = reinterpret_cast<std::uint8_t const* const*>(array.buffers);
  std::uint64_t bytes = buffers[0] == nullptr ? 0 : static_cast<std::uint64_t>(start % 8 + count + 7) / 8;
  std::pair<std::int64_t, std::int64_t> child_window{0, 0};
  if (list) {
    if (buffers[1] == nullptr) return bytes;
    auto const [begin, end] = host_offsets_window(buffers[1], width, start, count, "GeoArrow list");
    bytes += static_cast<std::uint64_t>(count + 1) * width;
    child_window = {begin, end - begin};
  } else if (std::string_view{schema.format} == "g") {
    return bytes + static_cast<std::uint64_t>(count) * 8;
  } else {
    auto const scale = fixed_size > 0 ? fixed_size : 1;
    child_window = {start * scale, count * scale};
  }
  for (std::int64_t child = 0; child < array.n_children; ++child)
    bytes += mirror_bytes(*schema.children[child], *array.children[child], child_window.first,
                          child_window.second, depth + 1);
  return bytes;
}

// The field of a normalized column whose offsets, if any, address its first
// chars_bytes chars.
NativeOrdinaryField field_of(std::uint32_t field_id, SourceColumnMetadata const& meta,
                             ::cudf::column_view view, std::int64_t chars_bytes) {
  NativeOrdinaryField field{field_id, meta.logical_type, meta.nullable,
                            static_cast<std::uint64_t>(view.null_count()), view};
  auto const binary = meta.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
  auto const bytes = parquet_byte_layout(view, binary);
  if (bytes.offsets != nullptr) {
    field.text_offsets_allocation = evidence(bytes.offsets, bytes.offsets_bytes);
    field.text_chars_allocation = evidence(bytes.chars, static_cast<std::uint64_t>(chars_bytes));
  } else {
    field.values_allocation = evidence(view.head(), fixed_bytes(view));
  }
  auto const mask_bytes = view.nullable()
                              ? static_cast<std::uint64_t>(::cudf::bitmask_allocation_size_bytes(
                                    view.offset() + view.size()))
                              : 0;
  field.validity_allocation = evidence(view.null_mask(), mask_bytes);
  return field;
}

NativeOrdinaryField unrepresented_field(std::uint32_t field_id, SourceColumnMetadata const& meta,
                                        ::cudf::size_type rows) {
  NativeOrdinaryField field{field_id, meta.logical_type, meta.nullable,
                            static_cast<std::uint64_t>(rows),
                            ::cudf::column_view{::cudf::data_type{::cudf::type_id::EMPTY}, rows, nullptr,
                                              nullptr, rows}};
  field.unrepresented = true;
  return field;
}

NativeOrdinaryField decoded_field(std::uint32_t field_id, SourceColumnMetadata const& meta,
                                  ::cudf::size_type rows, std::uint64_t null_count) {
  NativeOrdinaryField field{field_id, meta.logical_type, meta.nullable, null_count,
                            ::cudf::column_view{::cudf::data_type{::cudf::type_id::EMPTY}, rows, nullptr,
                                              nullptr, rows}};
  field.decoded = true;
  return field;
}

// Decodes source column `ordinal`'s WKB `view` (chars_bytes payload bytes,
// written on `stream`) with a minted identity and declared or record SRIDs,
// held per value only when the column's records carry their own labels
// (SourceColumnMetadata::geometry_record_labels).
// Optional retention can decline; required retention throws on failure so a
// private transport cannot escape as public values.
std::optional<SourceGeometry> decode_source_wkb(NativeContextState& native, std::size_t ordinal,
                                                ::cudf::column_view view, std::int64_t chars_bytes,
                                                std::int32_t srid, std::uint32_t family_mask, ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref resource,
                                                std::uint32_t decode_flags = CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY,
                                                bool required = false, bool record_labels = false) {
  native.refuse_on_input_stream("source geometry decode");
  auto* spatial = native.spatial_context();
  if (spatial == nullptr) {
    if (required) refuse(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "native source geometry needs CugeoGeometryCuda");
    return std::nullopt;
  }
  auto bytes = parquet_byte_layout(view, true);
  bytes.chars_bytes = static_cast<std::uint64_t>(chars_bytes);
  cugeo_geometry_cuda_cuda_wkb_column_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
  desc.kind = CUGEO_GEOMETRY_CUDA_ANY;
  desc.declared_family_mask = family_mask;
  desc.flags = decode_flags;
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  std::unique_ptr<::cudf::column> empty_offsets;
  auto status = cugeo::geometry::cudf_interop::describe_wkb_column(
      view, bytes, stream, resource, &desc, &empty_offsets, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    if (required) throw_spatial_failure(status, diagnostic, "describe native source geometry");
    return std::nullopt;
  }
  auto const version = next_identity();
  desc.identity = {};
  desc.identity.hi = version.hi;
  desc.identity.lo = version.lo;
  desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
  desc.identity.srid = srid;
  if (record_labels) {
    desc.identity.srid_mode=CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
    desc.flags|=CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID;
  }
  auto const flags = desc.flags;
  desc.cuda_context = native.cuda_context();
  desc.producer_stream = stream.get();
  desc.device_ordinal = native.device_ordinal();
  cugeo_geometry_cuda_cuda_wkb_decode_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
  desc.report = &report;
  cugeo_geometry_cuda_geometry* decoded{};
  cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  status = cugeo_geometry_cuda_geometry_decode_wkb_device(spatial, &desc, &decoded, &stats, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || decoded == nullptr) {
    if (decoded != nullptr) cugeo_geometry_cuda_geometry_release(decoded);
    if (required) {
      if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing native source geometry");
      if (status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && report.failed_rows != 0)
        throw wkb_record_error(static_cast<std::uint8_t>(report.first_failure_status));
      throw StatusError(wkb_decode_status(status, desc),
                        spatial_diagnostic_message(diagnostic, "decode native source geometry"));
    }
    return std::nullopt;
  }
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  status = cugeo_geometry_cuda_geometry_get_info(spatial, decoded, &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    cugeo_geometry_cuda_geometry_release(decoded);
    if (required) throw_spatial_failure(status, diagnostic, "inspect native source geometry");
    return std::nullopt;
  }
  return std::optional<SourceGeometry>{std::in_place, ordinal, decoded, info, report,
                                       std::uint32_t{CUGEO_GEOMETRY_CUDA_ANY}, flags, info.identity.srid, report.nonempty_multipolygon != 0};
}

// Keeps each planar XY native GeoArrow column of `rows` rows as decoded
// geometry instead of its completed WKB, which storage.columns[stored[column]]
// owns: frees the WKB, unless the decode
// is declined. Returns, per column, the null count of a column kept decoded.
std::vector<std::optional<std::uint64_t>> keep_decoded(
    NativeContextState& native, std::span<ColumnPlan const> plans,
    std::span<::cudf::column_view const> views, std::span<std::int64_t const> payload_bytes,
    std::span<std::optional<std::size_t> const> stored, ::cudf::size_type rows,
    SourceTableStorage& storage, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource) {
  std::vector<std::optional<std::uint64_t>> decoded(plans.size());
  if (rows == 0) return decoded;
  for (std::size_t column = 0; column < plans.size(); ++column) {
    auto const& plan = plans[column];
    if (plan.kind != Kind::geoarrow || (plan.meta.geometry_axes != CUGEO_GEOMETRY_CUDF_AXES_XY && plan.meta.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) ||
        !stored[column].has_value())
      continue;
    auto kept = decode_source_wkb(native, column, views[column], payload_bytes[column],
                                  plan.meta.geometry_srid, plan.meta.geometry_family_mask, stream, resource,
                                  plan.meta.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY ? 0u : std::uint32_t{CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY});
    if (!kept) continue;
    storage.geometries.push_back(std::move(*kept));
    decoded[column] = static_cast<std::uint64_t>(views[column].null_count());
    auto& owned = storage.columns[*stored[column]];
    storage.owned_bytes -= static_cast<std::uint64_t>(owned->alloc_size());
    owned.reset();
  }
  std::erase_if(storage.columns, [](auto const& owned) { return owned == nullptr; });
  return decoded;
}

// The EWKB SRID scans of a table's columns: each writes the column's first
// conflict to its device word, read with the table's one wait. A column with
// a declared EPSG CRS (srid_check) conflicts with a record of another nonzero
// SRID. A WKB Geometry (not Geography) column of unknown CRS carries record labels
// (SourceColumnMetadata::geometry_record_labels) when declared EWKB, whose
// records carry their SRIDs, or when a record carries an SRID other than 0.
class SridScans final {
 public:
  [[nodiscard]] static bool unknown_crs(ColumnPlan const& plan) noexcept {
    return plan.kind == Kind::binary && plan.meta.geometry &&
           plan.meta.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY &&
           plan.meta.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL;
  }

  SridScans(std::size_t columns, ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
      : stream_{stream},
        resource_{resource},
        host_(columns, arrow_import::kNoRow),
        device_{0, stream, resource} {}

  void scan(std::size_t index, ColumnPlan const& plan, ::cudf::column_view view) {
    auto const srid =
        plan.srid_check.has_value() ? plan.srid_check
        : unknown_crs(plan) && plan.declared != CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB
            ? std::optional<std::int32_t>{0}
            : std::nullopt;
    if (!srid.has_value() || view.size() == 0) return;
    if (!any_) {
      device_ = rmm::device_buffer{host_.size() * sizeof(std::int64_t), stream_, resource_};
      require_cuda(cudaMemcpyAsync(device_.data(), host_.data(), device_.size(),
                                   cudaMemcpyHostToDevice, stream_.get()),
                   "initialize EWKB SRID words");
      any_ = true;
    }
    auto const bytes = parquet_byte_layout(view, true);
    arrow_import::scan_srid_conflicts(bytes.chars, bytes.offsets,
                                      static_cast<int>(bytes.offset_width), view.size(),
                                      view.null_mask(), *srid,
                                      static_cast<std::int64_t*>(device_.data()) + index, stream_,
                                      resource_);
  }

  // Retires SRID scans and normalization not already completed by the caller;
  // records unknown-CRS record labels and refuses the first column whose
  // records contradict its declared EPSG CRS, in schema order.
  void complete(std::span<ColumnPlan> plans, bool normalization_pending) {
    if (any_)
      require_cuda(cudaMemcpyAsync(host_.data(), device_.data(), device_.size(),
                                   cudaMemcpyDeviceToHost, stream_.get()),
                   "read EWKB SRID words");
    if (any_ || normalization_pending)
      require_cuda(cudaStreamSynchronize(stream_.get()), "complete Arrow source normalization");
    for (std::size_t index = 0; index < host_.size(); ++index) {
      auto& plan = plans[index];
      auto const conflict = arrow_import::srid_conflict(host_[index]);
      if (unknown_crs(plan) && !plan.srid_check.has_value()) {
        plan.meta.geometry_record_labels =
            plan.declared == CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB || conflict.has_value();
        continue;
      }
      if (!conflict) continue;
      refuse(CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, column_label(plan.meta.name) + " row " +
                                      std::to_string(conflict->row) + " has EWKB SRID " +
                                      std::to_string(conflict->srid) +
                                      ", which contradicts its declared CRS EPSG:" +
                                      std::to_string(*plan.srid_check));
    }
  }

 private:
  ::cuda::stream_ref stream_;
  rmm::device_async_resource_ref resource_;
  std::vector<std::int64_t> host_;
  rmm::device_buffer device_;
  bool any_{};
};

// The table of the normalized columns `views`, whose text and binary
// offsets address their first chars_bytes chars and whose writes are complete.
cugeo_geometry_cudf_table* publish(cugeo_geometry_cudf_context* context, NativeContextState& native,
                     std::span<ColumnPlan const> plans, std::vector<::cudf::column_view> views,
                     std::span<std::int64_t const> chars_bytes,
                     std::span<std::optional<std::uint64_t> const> decoded, ::cudf::size_type rows,
                     SourceTableStorage storage, cugeo_geometry_cudf_external_owner* owner,
                     cugeo_geometry_cudf_bytes input_id, cugeo_geometry_cudf_bytes row_domain_name) {
  SourceTableMetadata metadata;
  metadata.source_row_count = static_cast<std::uint64_t>(rows);
  TablePreflight preflight{std::pmr::get_default_resource()};
  preflight.row_count = static_cast<std::uint64_t>(rows);
  preflight.input_id = append_text(
      preflight, std::string_view{reinterpret_cast<char const*>(input_id.data), input_id.size});
  preflight.row_domain_name = append_text(
      preflight,
      std::string_view{reinterpret_cast<char const*>(row_domain_name.data), row_domain_name.size});
  preflight.table_version = next_identity();
  preflight.table_owner = next_identity();
  preflight.row_domain_version = next_identity();
  preflight.row_domain_owner = next_identity();
  std::vector<NativeOrdinaryField> fields;
  fields.reserve(plans.size());
  for (std::size_t index = 0; index < plans.size(); ++index) {
    auto const& plan = plans[index];
    auto const field_id = static_cast<std::uint32_t>(index + 1);
    metadata.columns.push_back(plan.meta);
    fields.push_back(has_unrepresented_storage(plan.kind) ? unrepresented_field(field_id, plan.meta, rows)
                     : decoded[index].has_value()
                         ? decoded_field(field_id, plan.meta, rows, *decoded[index])
                         : field_of(field_id, plan.meta, views[index], chars_bytes[index]));
    ColumnPreflight record{};
    record.field_id = field_id;
    record.logical_type = plan.meta.logical_type;
    record.wkb_declared_family_mask = plan.wkb_declared_family_mask;
    if (plan.meta.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY && plan.meta.geometry &&
        plan.meta.geometry_encoding == "WKB")
      record.wkb_declared_family_mask = plan.meta.geometry_family_mask;
    record.decimal_precision = plan.meta.decimal_precision;
    record.decimal_scale = plan.meta.decimal_scale;
    record.time_unit = plan.meta.time_unit;
    record.timestamp_adjusted_to_utc = plan.meta.timestamp_adjusted_to_utc;
    record.type_digest = plan.meta.type_digest;
    record.nullable = plan.meta.nullable;
    record.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    record.layout = ordinary_layout(plan.meta.logical_type);
    record.field_name = append_text(preflight, plan.meta.name);
    record.row_count = static_cast<std::uint64_t>(rows);
    record.column_version = next_identity();
    record.column_owner = preflight.table_owner;
    record.storage_owner_handle = reinterpret_cast<std::uintptr_t>(owner);
    preflight.field_index.emplace(field_id, TableFieldIndexEntry{false, index});
    preflight.columns.push_back(record);
  }
  auto state = adopt_source_table(native, rows, std::move(metadata), std::move(fields),
                                  std::move(storage));
  auto* table = copy_native_table(context, preflight, std::move(state));
  return table;
}

void require_rows(NativeContextState const& native, std::int64_t rows) {
  if (rows > kRows || static_cast<std::uint64_t>(rows) > native.maximum_rows())
    refuse(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "an Arrow source of " + std::to_string(rows) +
                                     " rows exceeds the per-table row limit");
}

// The columns of `schema` with its geometry `declarations`, planned.
std::vector<ColumnPlan> plan_declared_columns(
    ArrowSchema const& schema, std::span<cugeo_geometry_cudf_arrow_geometry_declaration const> declarations) {
  auto plans = plan_arrow_columns(schema, declarations);
  for (auto const& declaration : declarations) {
    require_header(declaration, "Arrow geometry declaration ABI");
    if (declaration.reserved0 != 0 || !reserved_zero(declaration.reserved, 2))
      refuse(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "Arrow geometry declaration reserved fields");
    if (declaration.encoding != CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB &&
        declaration.encoding != CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB)
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow geometry declaration encoding");
  }
  return plans;
}

// The batches of one Arrow source, normalized one at a time and published as
// one table. Each copied batch's columns are owned pieces, charged to the
// context input envelope when the batch completes and concatenated by
// finish; a borrowed batch (the source's one CUDA batch) is published in
// place. The schema is borrowed.
class BatchImport final {
  // The device bytes a native GeoArrow import holds at once: per byte its
  // mirror uploads and per row (the CugeoGeometryCuda geometry and scratch, the
  // ISO WKB export and its copy). Measured on an RTX 6000 Ada at 6.1 per
  // byte and 138 per row at most over XY points, empty LineStrings and
  // Polygons, rounded up.
  static constexpr std::uint64_t kGeoArrowPerByte = 6;
  static constexpr std::uint64_t kGeoArrowPerRow = 144;

 public:
  BatchImport(NativeContextState& native, ArrowSchema const& schema,
              std::span<cugeo_geometry_cudf_arrow_geometry_declaration const> declarations, std::uint32_t flags,
              bool private_ewkb = false)
      : native_{native},
        schema_{schema},
        plans_{plan_declared_columns(schema, declarations)},
        registration_{native, flags, private_ewkb},
        pieces_(plans_.size()),
        piece_bytes_(plans_.size()),
        payload_bytes_(plans_.size(), 0),
        appended_nulls_(plans_.size(), 0),
        views_(plans_.size()),
        stored_(plans_.size()) {}

  [[nodiscard]] bool copy() const noexcept { return registration_.copy(); }
  [[nodiscard]] ::cuda::stream_ref stream() const noexcept { return registration_.stream(); }

  std::pmr::vector<std::unique_ptr<::cudf::column>> finish_geoarrow_columns(
      std::pmr::memory_resource* resource) {
    std::pmr::vector<std::unique_ptr<::cudf::column>> output{resource};
    output.reserve(plans_.size());
    for (std::size_t column = 0; column < plans_.size(); ++column) {
      if (plans_[column].kind != Kind::geoarrow)
        refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native GeoArrow batch normalization");
      if (stored_[column]) {
        output.push_back(std::move(storage_.columns[*stored_[column]]));
      } else {
        arrow_import::Piece const piece{views_[column], payload_bytes_[column]};
        output.push_back(arrow_import::assemble(plans_[column].type, {&piece, 1}, stream(),
                                                registration_.resource()));
      }
    }
    require_cuda(cudaStreamSynchronize(stream().get()), "complete GeoArrow batch normalization");
    registration_.release_exports();
    return output;
  }

  // Checks `device`, batch `index` of the source, against the schema and the
  // device type of the earlier batches, and adds its rows to the source's
  // (refused past the row limit). Reads no buffer.
  void check(ArrowDeviceArray const& device, std::size_t index) {
    if (device_type_.has_value() && device.device_type != *device_type_)
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "the batches of one Arrow source share one device type");
    if (device.device_type != ARROW_DEVICE_CPU && device.device_type != ARROW_DEVICE_CUDA)
      refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
             "Arrow device type " + std::to_string(device.device_type) +
                 " is not read; register CPU or CUDA device memory");
    if (device.device_type == ARROW_DEVICE_CUDA && device.device_id != native_.device_ordinal())
      refuse(CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, "an Arrow batch is on CUDA device " +
                                        std::to_string(device.device_id) +
                                        ", not the session's device " +
                                        std::to_string(native_.device_ordinal()));
    auto const& array = device.array;
    if (array.release == nullptr) refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "an Arrow batch was released");
    if (array.length < 0 || array.offset < 0 || array.n_children != schema_.n_children ||
        (array.n_children > 0 && array.children == nullptr))
      refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "Arrow batch " + std::to_string(index) +
                                      " differs from the source schema");
    if (array.null_count > 0 ||
        (array.n_buffers > 0 && array.buffers != nullptr && array.buffers[0] != nullptr &&
         array.null_count != 0))
      refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "an Arrow record batch row is null");
    for (std::size_t column = 0; column < plans_.size(); ++column) {
      auto const* child = array.children[column];
      if (child == nullptr)
        refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "Arrow batch " + std::to_string(index) + " lacks a column");
      if (has_unrepresented_storage(plans_[column].kind)) continue;
      auto const view = plans_[column].view_layout;
      auto const buffers = view ? std::nullopt : expected_buffers(plans_[column].kind);
      if ((view && (child->n_buffers < 3 || child->n_buffers > INT64_MAX / 8 || child->n_children != 0 ||
                    !arrow_import::window_fits(child->offset, child->length, array.offset,
                                               array.length, 0) ||
                    child->offset + array.offset + array.length > INT64_MAX / 16)) ||
          (buffers.has_value() && child->n_buffers != *buffers) || child->buffers == nullptr ||
          child->offset < 0 || child->length < array.offset + array.length)
        refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, column_label(plans_[column].meta.name) + " of batch " +
                                        std::to_string(index) +
                                        " differs from the source schema");
    }
    device_type_ = device.device_type;
    require_rows(native_, rows_ + array.length);
    rows_ += array.length;
    ++checked_;
  }

  // The batches checked so far.
  [[nodiscard]] std::size_t checked() const noexcept { return checked_; }

  // Checks the buffer pointers of a checked CUDA batch's columns, reading no
  // buffer.
  void check_cuda_buffers(ArrowDeviceArray const& device) const {
    auto const& array = device.array;
    for (std::size_t column = 0; column < plans_.size(); ++column) {
      auto const& plan = plans_[column];
      if (has_unrepresented_storage(plan.kind) || plan.kind == Kind::geoarrow) continue;
      auto const& child = *array.children[column];
      registration_.check_cuda_column(
          plan, registration_.cuda_column(plan, child, child.offset + array.offset,
                                          static_cast<::cudf::size_type>(array.length)));
    }
  }

  // Orders the import's stream after a CUDA batch's producer.
  void wait_for(cugeo_geometry_cudf_cuda_access const& access) const {
    require_header(access, "Arrow batch CUDA access ABI");
    if (access.producer_kind == CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT) {
      if (access.producer_handle == 0)
        refuse(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH, "a CUDA event producer names no event");
      if (auto const waited =
              cuStreamWaitEvent(reinterpret_cast<CUstream>(stream().get()),
                                reinterpret_cast<CUevent>(access.producer_handle), 0);
          waited != CUDA_SUCCESS)
        refuse(cuda_status_class(waited, CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH),
               "wait on an Arrow batch's sync event");
    } else if (access.producer_kind != CUGEO_GEOMETRY_CUDF_PRODUCER_READY) {
      refuse(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH, "an Arrow batch's producer is a CUDA event or ready");
    }
  }

  // Normalizes a checked batch whose producer the stream waits for, and
  // waits for that work: into owned pieces, charged to the input envelope,
  // or, when `borrow`, the source's one CUDA batch published in place.
  //
  // A CPU batch is normalized in consecutive row slices, each the most rows
  // (at least one) whose import_bytes fit the context's available device
  // bytes when it starts, and at most half the rows of a slice the device
  // memory refused before, which is retried from its first row once what
  // it added is freed; a whole batch that fits is one slice. So the peak is
  // one slice's import plus the pieces already kept, and the pieces hold the
  // batch's rows in order. A one-row slice the device memory refuses, and
  // any other refusal, ends the append; a refusal inside a batch of several
  // slices names the batch row its slice starts from, since the rows its
  // message counts start there. A column's NULL count the producer declares
  // for the batch is checked against its validity bitmap rows, a native
  // GeoArrow root's included, as normalize checks it for one slice.
  void append(ArrowDeviceArray const& device, bool borrow) {
    auto const& array = device.array;
    auto const rows = array.length;
    if (device.device_type != ARROW_DEVICE_CPU || rows == 0) {
      append_rows(device, borrow);
      return;
    }
    std::vector<std::int64_t> declared(plans_.size(), -1);
    std::vector<std::vector<std::int64_t>> view_offsets(plans_.size());
    for (std::size_t column = 0; column < plans_.size(); ++column) {
      if (has_unrepresented_storage(plans_[column].kind)) continue;
      auto const& child = *array.children[column];
      declared[column] = window_null_count(child, child.offset + array.offset, rows);
      if (plans_[column].view_layout)
        view_offsets[column] = host_view_offsets(child, child.offset + array.offset, rows,
                                                 column_label(plans_[column].meta.name));
    }
    std::fill(appended_nulls_.begin(), appended_nulls_.end(), 0);
    auto most = rows;
    for (std::int64_t first = 0; first < rows;) {
      auto const available = native_.available_device_bytes();
      auto high = std::min(most, rows - first);
      std::int64_t low = import_bytes(array, view_offsets, first, high) <= available ? high : 1;
      while (low < high) {
        auto const middle = high - (high - low) / 2;
        if (import_bytes(array, view_offsets, first, middle) <= available) low = middle;
        else high = middle - 1;
      }
      if (low < rows && first == 0) require_validity_bitmaps(array, declared);
      try {
        append_range(device, first, low);
      } catch (...) {
        if (low > 1 && device_memory_refused()) {
          most = low / 2;
          continue;
        }
        if (low == rows) throw;
        rethrow_from(first);
      }
      first += low;
    }
    for (std::size_t column = 0; column < plans_.size(); ++column) {
      if (declared[column] < 0 || declared[column] == appended_nulls_[column]) continue;
      require_validity_bitmaps(array, declared);
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
             column_label(plans_[column].meta.name) + " null count differs from its validity bitmap");
    }
  }

 private:
  // Refuses, as normalize does, a column of a CPU batch that declares NULL
  // rows without a validity bitmap.
  void require_validity_bitmaps(ArrowArray const& array, std::span<std::int64_t const> declared) {
    for (std::size_t column = 0; column < plans_.size(); ++column)
      if (declared[column] > 0 && array.children[column]->buffers[0] == nullptr)
        refuse(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
               column_label(plans_[column].meta.name) + " counts nulls without a validity bitmap");
  }

  // Rethrows the exception in flight; a StatusError names the batch row
  // `first` its slice starts from.
  [[noreturn]] static void rethrow_from(std::int64_t first) {
    try {
      throw;
    } catch (StatusError const& error) {
      throw StatusError(error.status(),
                        "Arrow batch rows from " + std::to_string(first) + ": " + error.what(),
                        error.reason());
    }
  }

  // Rows [first, first + count) of a CPU batch through append_rows. When it
  // fails, the pieces, payload and NULL counts it added and the exports it
  // holds are freed first, so the import is as it was before the call.
  void append_range(ArrowDeviceArray const& device, std::int64_t first, std::int64_t count) {
    auto slice = device;
    slice.array.offset += first;
    slice.array.length = count;
    std::vector<std::size_t> held(plans_.size());
    for (std::size_t column = 0; column < plans_.size(); ++column)
      held[column] = pieces_[column].size();
    auto const payload = payload_bytes_;
    auto const nulls = appended_nulls_;
    try {
      append_rows(slice, false);
    } catch (...) {
      for (std::size_t column = 0; column < plans_.size(); ++column) {
        pieces_[column].resize(held[column]);
        piece_bytes_[column].resize(held[column]);
      }
      payload_bytes_ = payload;
      appended_nulls_ = nulls;
      registration_.abandon_exports();
      throw;
    }
  }

  // Device bytes a CPU batch's rows [first, first + count) are budgeted to
  // take while append_rows normalizes them: per column, its uploaded bytes
  // plus twice its normalized bytes and mask (the normalized values and the
  // owned piece copied from them; text offsets counted at 8 bytes), and for
  // native GeoArrow the measured bytes per uploaded byte and per row. Reads
  // host offsets at the windows' ends and the batch's cumulative view lengths,
  // never payloads.
  std::uint64_t import_bytes(ArrowArray const& array,
                             std::span<std::vector<std::int64_t> const> view_offsets,
                             std::int64_t first, std::int64_t count) const {
    auto const rows = static_cast<std::uint64_t>(count);
    std::uint64_t bytes{};
    for (std::size_t column = 0; column < plans_.size(); ++column) {
      auto const& plan = plans_[column];
      if (has_unrepresented_storage(plan.kind)) continue;
      auto const& child = *array.children[column];
      if (plan.kind == Kind::geoarrow) {
        bytes += kGeoArrowPerByte * mirror_bytes(*plan.field, child, array.offset + first, count, 0) +
                 kGeoArrowPerRow * rows;
        continue;
      }
      auto const offset = child.offset + array.offset + first;
      auto const bits = [&](int buffer) -> std::uint64_t {
        return child.buffers[buffer] == nullptr
                   ? 0
                   : static_cast<std::uint64_t>(offset % 8 + count + 7) / 8;
      };
      auto uploaded = bits(0);
      auto normalized = 2 * bits(0) + 2 * sizeof(::cudf::bitmask_type);
      if (plan.kind == Kind::boolean) {
        uploaded += bits(1);
        normalized += 2 * rows;
      } else if (plan.kind == Kind::text || plan.kind == Kind::binary) {
        if (plan.view_layout) {
          auto const& offsets = view_offsets[column];
          auto const chars = static_cast<std::uint64_t>(offsets[first + count] - offsets[first]);
          uploaded += (rows + 1) * 8 + chars;
          normalized += 2 * ((rows + 1) * 8 + chars);
        } else if (child.buffers[1] != nullptr) {
          auto const [begin, end] =
              host_offsets_window(static_cast<std::uint8_t const*>(child.buffers[1]), plan.width,
                                  offset, count, column_label(plan.meta.name));
          auto const chars = static_cast<std::uint64_t>(end - begin);
          uploaded += (rows + 1) * static_cast<std::uint64_t>(plan.width) + chars;
          normalized += 2 * ((rows + 1) * 8 + chars);
        }
      } else {
        uploaded += rows * static_cast<std::uint64_t>(plan.width);
        normalized += 2 * rows * static_cast<std::uint64_t>(::cudf::size_of(plan.type));
      }
      bytes += uploaded + normalized;
    }
    return bytes;
  }

  void append_rows(ArrowDeviceArray const& device, bool borrow) {
    borrow_ = borrow;
    auto const host = device.device_type == ARROW_DEVICE_CPU;
    auto const& array = device.array;
    auto const rows = static_cast<::cudf::size_type>(array.length);
    std::deque<HostViewBuffers> host_staging;
    cugeo::geometry::cudf_interop::wait_on_unwind const drain{stream()};
    SourceTableStorage staging;
    std::vector<std::unique_ptr<MirrorNode>> trees(plans_.size());
    std::vector<DeviceColumn> devices(plans_.size());
    // A CUDA GeoArrow column's windows are derived on the device, read with
    // the batch's survey; its mirror is built after it.
    std::vector<std::int64_t> records;
    std::vector<std::size_t> roots(plans_.size());
    for (std::size_t column = 0; column < plans_.size(); ++column) {
      auto const& plan = plans_[column];
      if (has_unrepresented_storage(plan.kind)) continue;
      auto const& child = *array.children[column];
      auto const offset = child.offset + array.offset;
      if (plan.kind == Kind::geoarrow) {
        devices[column].rows = rows;
        devices[column].null_count = window_null_count(child, offset, rows);
        if (host) {
          MirrorWalk walk{registration_, staging, true};
          auto tree = mirror(walk, *plan.field, child, array.offset, array.length, 0);
          if (rows != 0) {
            trees[column] = std::move(tree);
            devices[column].array = &trees[column]->array;
          }
        } else {
          roots[column] = records.size() / arrow_import::window::kWords;
          check_tree(registration_, *plan.field, child, array.offset, array.length,
                     rows == 0 ? nullptr : &records, -1, 0);
        }
      } else {
        devices[column] = host ? registration_.host_column(plan, child, offset, rows, staging, host_staging)
                               : registration_.cuda_column(plan, child, offset, rows);
        if (!host && plan.view_layout) registration_.prepare_views(plan, devices[column], staging);
      }
    }
    auto facts = registration_.survey(plans_, devices, records);
    for (std::size_t column = 0; column < plans_.size(); ++column) {
      if (host || rows == 0 || plans_[column].kind != Kind::geoarrow) continue;
      MirrorWalk walk{registration_, staging, false, facts.derived(), roots[column]};
      trees[column] = mirror(walk, *plans_[column].field, *array.children[column], array.offset,
                             array.length, 0);
      devices[column].array = &trees[column]->array;
    }
    std::uint64_t charged{};
    auto const take = [&](std::size_t column, Published published) {
      payload_bytes_[column] += published.payload_bytes;
      if (borrow) {
        if (published.owned) {
          stored_[column] = storage_.columns.size();
          storage_.owned_bytes += static_cast<std::uint64_t>(published.owned->alloc_size());
          storage_.columns.push_back(std::move(published.owned));
        }
        views_[column] = published.view;
        return;
      }
      if (!published.owned) {
        arrow_import::Piece const piece{published.view, published.payload_bytes};
        published.owned = arrow_import::assemble(published.view.type(), {&piece, 1}, stream(),
                                                 registration_.resource());
      }
      charged += static_cast<std::uint64_t>(published.owned->alloc_size());
      pieces_[column].push_back(std::move(published.owned));
      piece_bytes_[column].push_back(published.payload_bytes);
    };
    auto const exported = [&](std::size_t column) {
      return plans_[column].kind == Kind::geoarrow && rows != 0;
    };
    for (std::size_t column = 0; column < plans_.size(); ++column) {
      auto const& plan = plans_[column];
      if (has_unrepresented_storage(plan.kind)) continue;
      if (exported(column)) {
        registration_.enqueue_geoarrow(column, plan, devices[column], facts.slots(column));
        continue;
      }
      take(column, registration_.normalize(plan, devices[column], facts.facts(column),
                                           facts.masks[column],
                                           facts.slots(column) + BatchFacts::kFailure, borrow,
                                           borrow ? storage_ : staging));
    }
    registration_.finish(plans_, facts);
    for (std::size_t column = 0; column < plans_.size(); ++column)
      appended_nulls_[column] +=
          facts.facts(column)[exported(column)
                                  ? BatchFacts::kOutcome + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT
                                  : BatchFacts::kNulls];
    for (std::size_t column = 0; column < plans_.size(); ++column)
      if (exported(column)) take(column, registration_.geoarrow(column, facts.facts(column)));
    if (charged != 0) charges_.push_back(admit_owned_input(native_, charged, "Arrow batch"));
  }

 public:
  // The table of every appended batch: copied pieces concatenated column by
  // column, each column's pieces freed in stream order once its
  // concatenation is enqueued, and their charge returned before the table's
  // storage is charged. `owner` retains a borrowed batch's producer.
  cugeo_geometry_cudf_table* finish(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_external_owner* owner, cugeo_geometry_cudf_bytes input_id,
                      cugeo_geometry_cudf_bytes row_domain_name) {
    cugeo::geometry::cudf_interop::wait_on_unwind const drain{stream()};
    if (!borrow_) {
      for (std::size_t column = 0; column < plans_.size(); ++column) {
        if (has_unrepresented_storage(plans_[column].kind)) continue;
        auto& pieces = pieces_[column];
        std::unique_ptr<::cudf::column> whole;
        if (pieces.size() == 1) {
          whole = std::move(pieces.front());
        } else {
          std::vector<arrow_import::Piece> parts;
          parts.reserve(pieces.size());
          for (std::size_t at = 0; at < pieces.size(); ++at)
            parts.push_back({pieces[at]->view(), piece_bytes_[column][at]});
          whole = arrow_import::assemble(plans_[column].type, parts, stream(),
                                         registration_.resource());
        }
        // Freed in stream order, after the copies assemble enqueued.
        pieces.clear();
        views_[column] = whole->view();
        stored_[column] = storage_.columns.size();
        storage_.owned_bytes += static_cast<std::uint64_t>(whole->alloc_size());
        storage_.columns.push_back(std::move(whole));
      }
    }
    auto const rows = static_cast<::cudf::size_type>(rows_);
    SridScans scans{plans_.size(), stream(), registration_.resource()};
    for (std::size_t column = 0; column < plans_.size(); ++column)
      if (!has_unrepresented_storage(plans_[column].kind))
        scans.scan(column, plans_[column], views_[column]);
    scans.complete(plans_, true);
    registration_.release_exports();
    auto const decoded = keep_decoded(native_, plans_, views_, payload_bytes_, stored_, rows,
                                      storage_, stream(), registration_.resource());
    charges_.clear();
    return publish(context, native_, plans_, std::move(views_), payload_bytes_, decoded, rows,
                   std::move(storage_), owner, input_id, row_domain_name);
  }

 private:
  NativeContextState& native_;
  ArrowSchema const& schema_;
  std::vector<ColumnPlan> plans_;
  Registration registration_;
  std::optional<ArrowDeviceType> device_type_;
  std::int64_t rows_{};
  std::size_t checked_{};
  bool borrow_{};
  // The input envelope charge of each appended batch's pieces.
  std::vector<persistent_input_reservation> charges_;
  // Per column, each copied batch's piece and its payload bytes.
  std::vector<std::vector<std::unique_ptr<::cudf::column>>> pieces_;
  std::vector<std::vector<std::int64_t>> piece_bytes_;
  std::vector<std::int64_t> payload_bytes_;
  // Per column, the NULL rows the validity bitmaps of the current CPU
  // batch's appended rows hold.
  std::vector<std::int64_t> appended_nulls_;
  std::vector<::cudf::column_view> views_;
  std::vector<std::optional<std::size_t>> stored_;
  SourceTableStorage storage_;
};

// Every batch of `descriptor`, checked before any is read and appended in
// order; a single CUDA batch is borrowed unless the import copies.
cugeo_geometry_cudf_table* import_batches(cugeo_geometry_cudf_context* context, NativeContextState& native,
                            cugeo_geometry_cudf_arrow_table_import_desc const& descriptor) {
  BatchImport import{native, *static_cast<ArrowSchema const*>(descriptor.schema),
                     std::span<cugeo_geometry_cudf_arrow_geometry_declaration const>{
                         descriptor.geometries, static_cast<std::size_t>(descriptor.geometry_count)},
                     descriptor.flags};
  auto const* batches = static_cast<ArrowDeviceArray const*>(descriptor.batches);
  auto const count = static_cast<std::size_t>(descriptor.batch_count);
  for (std::size_t batch = 0; batch < count; ++batch) import.check(batches[batch], batch);
  cugeo::geometry::cudf_interop::wait_on_unwind const drain{import.stream()};
  auto const host = count != 0 && batches[0].device_type == ARROW_DEVICE_CPU;
  if (!host) {
    for (std::size_t batch = 0; batch < count; ++batch) import.check_cuda_buffers(batches[batch]);
    for (std::size_t batch = 0; batch < count; ++batch)
      import.wait_for(descriptor.batch_access[batch]);
  }
  auto const borrow = !host && !import.copy() && count == 1;
  for (std::size_t batch = 0; batch < count; ++batch) import.append(batches[batch], borrow);
  return import.finish(context, borrow ? descriptor.storage_owner : nullptr, descriptor.input_id,
                       descriptor.row_domain_name);
}

// The plan of a result column. A GEOMETRY_GEOARROW column is planned from
// `geoarrow`, its GeoArrow field, as an Arrow producer's native GeoArrow
// column is.
// CRS and edges facts for a result geometry column, including an EWKB
// column's unknown CRS declaration.
cugeo::geometry::metadata::GeoArrowField result_wkb_facts(ResultColumnRecord const& record) {
  if (record.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB && record.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR) return {};
  ArrowFieldMetadataSpec field;
  field.logical_type = record.logical_type;
  field.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB;
  field.srid = record.srid;
  field.geometry_crs_state = record.geometry_crs_state;
  auto const metadata = arrow_type_metadata(std::pmr::new_delete_resource(), field);
  return cugeo::geometry::metadata::parseGeoArrowMetadata(
      arrow_metadata_value(arrow_metadata_blob(metadata.data()), "ARROW:extension:metadata")
          .value_or(std::string_view{}));
}

ColumnPlan plan_result_column(ResultColumnRecord const& record, ResultRecords const& records,
                              ArrowSchema const* geoarrow) {
  if (spatial_logical_type(record.logical_type) &&
      record.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) {
    if (geoarrow == nullptr) refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result GeoArrow field");
    auto plan = plan_column(*geoarrow, 0);
    if (record.srid == 0) plan.meta.geometry_crs_state = record.geometry_crs_state;
    finish_type(plan);
    return plan;
  }
  ColumnPlan plan;
  auto const name = records.text(record.name);
  plan.meta.name.assign(reinterpret_cast<char const*>(name.data()), name.size());
  plan.meta.nullable = record.nullable != 0;
  using ::cudf::type_id;
  auto const unit = [&](type_id milli, type_id micro) {
    return record.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND ? milli : micro;
  };
  switch (record.logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN:
      fixed(plan, type_id::BOOL8, 1);
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32: fixed(plan, type_id::INT32, 4); break;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64: fixed(plan, type_id::INT64, 8); break;
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: fixed(plan, type_id::FLOAT64, 8); break;
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE: fixed(plan, type_id::TIMESTAMP_DAYS, 4); break;
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
      fixed(plan, unit(type_id::TIMESTAMP_MILLISECONDS, type_id::TIMESTAMP_MICROSECONDS), 8);
      plan.meta.time_unit = record.time_unit;
      plan.meta.timestamp_adjusted_to_utc = record.timestamp_adjusted_to_utc;
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      fixed(plan, unit(type_id::DURATION_MILLISECONDS, type_id::DURATION_MICROSECONDS), 8);
      plan.meta.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT64;
      plan.meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
      plan.meta.time_unit = record.time_unit;
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
      fixed(plan, decimal_type_id(record.decimal_precision),
            static_cast<int>(decimal_value_bytes(record.decimal_precision)));
      plan.type = ::cudf::data_type{plan.type.id(), -record.decimal_scale};
      plan.meta.decimal_precision = record.decimal_precision;
      plan.meta.decimal_scale = record.decimal_scale;
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC:
      plan.kind = Kind::text;
      plan.type = ::cudf::data_type{type_id::STRING};
      plan.meta.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_TEXT;
      plan.meta.logical_type = record.logical_type;
      break;
    case CUGEO_GEOMETRY_CUDF_TYPE_BINARY:
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY:
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY:
      plan.kind = Kind::binary;
      plan.type = ::cudf::data_type{type_id::STRING};
      plan.meta.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
      plan.meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
      if (spatial_logical_type(record.logical_type)) {
        plan.declared = record.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB ? CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB
                                                                    : CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB;
        auto facts = result_wkb_facts(record);
        if (record.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR && record.srid == 0 &&
            record.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL)
          facts.crs = cugeo::geometry::metadata::Crs::Null;
        if (record.geometry_auto_type != 0) {
          if (!geoarrow_or_wkb_type_valid(record.geometry_auto_type))
            refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result auto geometry type");
          plan.wkb_declared_family_mask = record.geometry_auto_type % 1000 == 5
              ? CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING
              : CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
        }
        declare_geometry(plan, facts, 0, 0, record.logical_type);
        if (plan.declared == CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB ||
            (record.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY && facts.crs == cugeo::geometry::metadata::Crs::Null))
          declare_sql_geometry(plan, facts);
        if (record.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) {
          plan.meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY;
          declare_sql_geometry(plan, facts);
        }
        if (record.srid == 0) plan.meta.geometry_crs_state = record.geometry_crs_state;
      }
      break;
    default:
      opaque(plan, CUGEO_GEOMETRY_CUDF_SOURCE_OTHER);
      break;
  }
  finish_type(plan);
  return plan;
}

// The GeoArrow field of a GEOMETRY_GEOARROW result column: its name,
// nullability, the extension metadata and layout the Arrow export publishes
// for it, and, once aliased, its array over the result's buffers, which
// holds a reference to the result until destroyed.
class ResultGeoArrowField final {
 public:
  ResultGeoArrowField(std::string name, bool nullable, std::uint32_t logical_type, std::uint32_t geometry_type,
                      std::int32_t srid)
      : name_(std::move(name)) {
    if (!geoarrow_type_valid(geometry_type))
      refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result GeoArrow type");
    ArrowFieldMetadataSpec field;
    field.logical_type = logical_type;
    field.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW;
    field.geometry_type = geometry_type;
    field.srid = srid;
    metadata_ = arrow_type_metadata(std::pmr::new_delete_resource(), field);
    child_count_ =
        make_geoarrow_schema_children(std::pmr::new_delete_resource(), geometry_type, children_);
    schema_.format = geoarrow_top_format(geometry_type);
    schema_.name = name_.c_str();
    schema_.metadata = metadata_.data();
    schema_.flags = nullable ? ARROW_FLAG_NULLABLE : 0;
    schema_.n_children = child_count_;
    schema_.children = children_;
    // Borrowed by the planner and the import, which never release it; the
    // children are freed by the destructor.
    schema_.release = [](ArrowSchema* schema) { schema->release = nullptr; };
  }
  ResultGeoArrowField(ResultGeoArrowField const&) = delete;
  ResultGeoArrowField& operator=(ResultGeoArrowField const&) = delete;
  ~ResultGeoArrowField() {
    if (array_.release != nullptr) array_.release(&array_);
    free_geoarrow_schema_children(std::pmr::new_delete_resource(), children_, child_count_);
  }

  // Builds the array over `buffers`, the column's buffers in `result`.
  void alias(GeoArrowBuffers const& buffers, cugeo_geometry_cudf_result* result) {
    array_ = make_geoarrow_array(
        buffers, result,
        [](void* owner) noexcept { static_cast<cugeo_geometry_cudf_result*>(owner)->retain(); },
        [](void* owner) noexcept { static_cast<cugeo_geometry_cudf_result*>(owner)->release(); });
  }

  [[nodiscard]] ArrowSchema const& schema() const noexcept { return schema_; }
  [[nodiscard]] ArrowArray const& array() const noexcept { return array_; }

 private:
  std::string name_;
  std::pmr::vector<char> metadata_;
  ArrowSchema* children_[4]{};
  std::uint32_t child_count_{};
  ArrowSchema schema_{};
  ArrowArray array_{};
};

// A result's columns, borrowed from its storage where canonical: text and
// binary get offsets of text_offsets_width over the result's bytes, the
// result's own when they start at zero, are aligned and have that width.
cugeo_geometry_cudf_table* import_result(cugeo_geometry_cudf_context* context, NativeContextState& native,
                           cugeo_geometry_cudf_arrow_table_import_desc const& descriptor) {
  auto* result = descriptor.result;
  if (result->creator_pid() != current_process_id())
    refuse(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "result of another process");
  if (result->context() != context)
    refuse(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "a result registers only in the context that produced it");
  if (descriptor.geometry_count != 0)
    refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "a result source declares its own geometry columns");
  auto const& state = result->state();
  auto const& records = state.records();
  auto const& selected = state.selected_table_view();
  auto const columns = records.columns();
  if (static_cast<std::size_t>(selected.num_columns()) != columns.size())
    refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result column extent");
  require_rows(native, selected.num_rows());
  Registration registration{native, descriptor.flags, false};
  auto const stream = registration.stream();
  cugeo::geometry::cudf_interop::wait_on_unwind const drain{stream};
  if (state.completion_event() != nullptr) {
    if (auto const waited =
            cuStreamWaitEvent(reinterpret_cast<CUstream>(stream.get()), state.completion_event(), 0);
        waited != CUDA_SUCCESS)
      refuse(cuda_status_class(waited, CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH), "wait on the result's completion");
  }
  std::vector<ColumnPlan> plans;
  plans.reserve(columns.size());
  std::vector<std::unique_ptr<ResultGeoArrowField>> geoarrow(columns.size());
  for (std::size_t index = 0; index < columns.size(); ++index) {
    auto const& record = columns[index];
    if (spatial_logical_type(record.logical_type) &&
        record.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) {
      auto const name = records.text(record.name);
      geoarrow[index] = std::make_unique<ResultGeoArrowField>(
          std::string(reinterpret_cast<char const*>(name.data()), name.size()),
          record.nullable != 0, record.logical_type, record.geometry_type, record.srid);
    }
    plans.push_back(plan_result_column(record, records,
                                       geoarrow[index] ? &geoarrow[index]->schema() : nullptr));
  }
  if (descriptor.geometry_crs_count > plans.size())
    refuse(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "result source CRS column count");
  std::vector<bool> declared_crs(plans.size());
  for (std::uint64_t index = 0; index < descriptor.geometry_crs_count; ++index) {
    auto const& declaration = descriptor.geometry_crs[index];
    require_header(declaration, "result source CRS ABI");
    if (!reserved_zero(declaration.reserved, 2))
      refuse(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "result source CRS reserved fields");
    require_bytes(declaration.column_name, 1u << 20, true, "result source CRS column");
    auto const name = std::string{reinterpret_cast<char const*>(declaration.column_name.data),
                                  static_cast<std::size_t>(declaration.column_name.size)};
    auto const found = std::find_if(plans.begin(), plans.end(),
        [&](auto const& plan) { return plan.meta.name == name; });
    if (found == plans.end() || !found->meta.geometry)
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "result source CRS names no geometry column");
    auto const ordinal = static_cast<std::size_t>(found - plans.begin());
    if (declared_crs[ordinal] || declaration.srid != found->meta.geometry_srid ||
        declaration.state > CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER ||
        declaration.format > CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_TEXT)
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "result source CRS declaration disagrees with result");
    require_bytes(declaration.definition, 4u << 20, false, "result source CRS definition");
    auto definition = declaration.definition.size == 0 ? std::string{} :
        std::string{reinterpret_cast<char const*>(declaration.definition.data),
                    static_cast<std::size_t>(declaration.definition.size)};
    if ((declaration.format == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_NONE) != definition.empty() ||
        ((declaration.state <= CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL) != definition.empty()) ||
        (declaration.state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT &&
         declaration.format != CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON))
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "result source CRS definition extent");
    declared_crs[ordinal] = true;
    found->meta.geometry_crs_state = declaration.state;
    found->meta.geometry_crs_format = declaration.format;
    found->meta.geometry_crs = std::move(definition);
  }
  SourceTableStorage storage;
  std::vector<::cudf::column_view> views(plans.size());
  std::vector<std::int64_t> payload_bytes(plans.size(), 0);
  auto const rows = selected.num_rows();
  std::vector<std::optional<std::size_t>> stored(plans.size());
  std::vector<ColumnPlan> reads = plans;
  std::vector<DeviceColumn> devices(plans.size());
  for (std::size_t index = 0; index < plans.size(); ++index) {
    auto const& plan = plans[index];
    if (has_unrepresented_storage(plan.kind)) continue;
    auto& device = devices[index];
    if (plan.kind == Kind::geoarrow) {
      device.rows = rows;
      if (rows == 0) continue;
      auto const buffers = state.geoarrow_buffers();
      if (index >= buffers.size() || buffers[index].geometry_type != columns[index].geometry_type)
        refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result GeoArrow buffers");
      geoarrow[index]->alias(buffers[index], result);
      device.array = &geoarrow[index]->array();
      continue;
    }
    auto const view = selected.column(static_cast<::cudf::size_type>(index));
    device = DeviceColumn{rows, static_cast<std::int64_t>(view.null_count())};
    device.validity = reinterpret_cast<std::uint8_t const*>(view.null_mask());
    device.validity_bit = static_cast<std::uint64_t>(view.offset());
    auto& read = reads[index];
    if (plan.kind == Kind::text || plan.kind == Kind::binary) {
      auto const bytes = parquet_byte_layout(view, plan.kind == Kind::binary);
      read.width = static_cast<int>(bytes.offset_width);
      device.offsets = bytes.offsets;
      device.chars = bytes.chars;
      if (rows != 0 && device.offsets == nullptr)
        refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result text layout");
    } else {
      device.values = view.head<std::uint8_t>() + static_cast<std::int64_t>(view.offset()) * plan.width;
    }
  }
  auto facts = registration.survey(reads, devices, {});
  auto const take = [&](std::size_t index, Published published) {
    payload_bytes[index] = published.payload_bytes;
    if (published.owned) {
      stored[index] = storage.columns.size();
      storage.owned_bytes += static_cast<std::uint64_t>(published.owned->alloc_size());
      storage.columns.push_back(std::move(published.owned));
    }
    views[index] = published.view;
  };
  auto const exported = [&](std::size_t index) {
    return plans[index].kind == Kind::geoarrow && rows != 0;
  };
  for (std::size_t index = 0; index < plans.size(); ++index) {
    if (has_unrepresented_storage(plans[index].kind)) continue;
    if (exported(index)) {
      registration.enqueue_geoarrow(index, reads[index], devices[index], facts.slots(index));
      continue;
    }
    take(index, registration.normalize(reads[index], devices[index], facts.facts(index),
                                       facts.masks[index],
                                       facts.slots(index) + BatchFacts::kFailure, true, storage));
  }
  registration.finish(reads, facts);
  for (std::size_t index = 0; index < plans.size(); ++index)
    if (exported(index)) take(index, registration.geoarrow(index, facts.facts(index)));
  SridScans scans{plans.size(), stream, registration.resource()};
  for (std::size_t column = 0; column < plans.size(); ++column)
    if (!has_unrepresented_storage(plans[column].kind))
      scans.scan(column, plans[column], views[column]);
  scans.complete(plans, std::any_of(plans.begin(), plans.end(), [&](ColumnPlan const& plan) {
    return plan.kind == Kind::geoarrow && rows != 0;
  }));
  registration.release_exports();
  auto const decoded = keep_decoded(native, plans, views, payload_bytes, stored, rows, storage,
                                    stream, registration.resource());
  result->retain();
  cugeo_geometry_cudf_external_owner* owner{};
  try {
    owner = allocate_object<cugeo_geometry_cudf_external_owner>(
        context->memory_resource(), result,
        [](void* value) { static_cast<cugeo_geometry_cudf_result*>(value)->release(); }, current_process_id());
  } catch (...) {
    result->release();
    throw;
  }
  struct Release final {
    cugeo_geometry_cudf_external_owner* value;
    ~Release() { release_external_owner(value); }
  } release{owner};
  return publish(context, native, plans, std::move(views), payload_bytes, decoded, rows,
                 std::move(storage), owner, descriptor.input_id, descriptor.row_domain_name);
}

// Rows [first, first + rows) of `view`, of which `nulls` are NULL: the same
// storage, at the row offset.
::cudf::column_view rows_of(::cudf::column_view view, ::cudf::size_type first, ::cudf::size_type rows,
                          std::uint64_t nulls) {
  return {view.type(),
          rows,
          view.head(),
          view.null_mask(),
          static_cast<::cudf::size_type>(nulls),
          view.offset() + first,
          {view.child_begin(), view.child_end()}};
}

// The ISO WKB of rows [first, first + rows) of `kept`,
// copied into an owned column as a registration copies a native GeoArrow
// column's export. The public representation is ISO WKB; no
// rows are the empty column, without a CugeoGeometryCuda call. Waits for the stream
// before it returns, and before the export is released on a throw.
Published export_source_geometry(NativeContextState& native, SourceGeometry const& kept,
                                 ::cudf::size_type first, ::cudf::size_type rows) {
  auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native.execution_stream())};
  if (rows == 0) {
    auto empty = arrow_import::assemble(::cudf::data_type{::cudf::type_id::STRING}, {}, stream,
                                        native.input_resource());
    require_cuda(cudaStreamSynchronize(stream.get()), "write an empty selected WKB column");
    auto const view = empty->view();
    return {view, std::move(empty), 0};
  }
  auto* spatial = native.spatial_context();
  if (spatial == nullptr)
    refuse(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "a decoded source column needs CugeoGeometryCuda");
  cugeo::geometry::cudf_interop::geometry_export exported;
  cugeo::geometry::cudf_interop::wait_on_unwind const retire{stream};
  run_geometry_export(exported, spatial, kept.geometry(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, static_cast<std::uint64_t>(first), static_cast<std::uint64_t>(rows), {});
  auto const payload = static_cast<std::int64_t>(exported.info().payload_bytes);
  arrow_import::Piece const piece{
      cugeo::geometry::cudf_interop::export_wkb_view(exported.array(), ::cudf::type_id::INT64), payload};
  auto owned = arrow_import::assemble(piece.view.type(), {&piece, 1}, stream,
                                      native.input_resource());
  // Export storage is freed without stream ordering.
  require_cuda(cudaStreamSynchronize(stream.get()), "copy a decoded source column's WKB");
  auto const view = owned->view();
  return {view, std::move(owned), payload};
}

// Keeps the original members beside a selection's public ISO values. The
// SDK gather owns its output and completes before the index buffer retires.
SourceGeometry select_original_geometry(NativeContextState& native, SourceGeometry const& kept,
                                        std::size_t ordinal, ::cudf::size_type first,
                                        ::cudf::size_type rows) {
  if (first == 0 && static_cast<std::uint64_t>(rows) == kept.info().rows) {
    cugeo_geometry_cuda_geometry_retain(kept.geometry());
    return {ordinal, kept.geometry(), kept.info(), std::nullopt, kept.kind(), kept.flags(),
            kept.srid(), kept.nonempty_multipolygon()};
  }
  auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native.execution_stream())};
  cugeo::geometry::cudf_interop::wait_on_unwind const drain{stream};
  auto indices = ::cudf::sequence(rows, ::cudf::numeric_scalar<std::uint64_t>(first, true, stream, native.input_resource()),
                                stream, native.input_resource());
  auto selection = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
  selection.count = static_cast<std::uint64_t>(rows);
  selection.rows = rows == 0 ? nullptr : indices->view().data<std::uint64_t>();
  selection.rows_bytes = selection.count * sizeof(std::uint64_t);
  auto const version = next_identity();
  selection.identity = kept.info().identity;
  selection.identity.hi = version.hi;
  selection.identity.lo = version.lo;
  selection.cuda_context = native.cuda_context();
  selection.producer_stream = reinterpret_cast<CUstream>(stream.get());
  selection.device_ordinal = native.device_ordinal();
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto* source = kept.geometry();
  cugeo_geometry_cuda_geometry* gathered{};
  auto status = cugeo_geometry_cuda_geometry_gather_device(native.spatial_context(), &source, 1, &selection,
                                             &gathered, &stats, &diagnostic);
  struct Release final {
    cugeo_geometry_cuda_geometry* value;
    ~Release() { if (value != nullptr) cugeo_geometry_cuda_geometry_release(value); }
  } release{gathered};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "select original geometry");
  if (gathered == nullptr) refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing selected original geometry");
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  status = cugeo_geometry_cuda_geometry_get_info(native.spatial_context(), gathered, &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "inspect selected original");
  release.value = nullptr;
  return {ordinal, gathered, info, std::nullopt, kept.kind(), kept.flags(), kept.srid(),
          kept.nonempty_multipolygon() == false ? std::optional{false} : std::nullopt};
}

// Geometry sources admit XY Point, LineString and polygonal values; geography
// sources keep their stored axes and admit Point and polygonal values.
void require_eager_geometry(SourceGeometry const& geometry, SourceColumnMetadata const& column) {
  auto const& info = geometry.info();
  if (column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) {
    if (!source_geometry_families_valid(info.family_mask))
      refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geography source requires Point or polygonal values");
    return;
  }
  constexpr auto polygonal = CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
  constexpr auto supported = CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | polygonal;
  auto const axes = column.geometry_axes;
  if ((axes != 0 && axes != CUGEO_GEOMETRY_CUDF_AXES_XY) ||
      (info.rows != 0 && info.axes_mask != CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) ||
      (info.family_mask & ~supported) != 0)
    refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry source requires XY Point, LineString or polygonal values");
}

void require_empty_mixed_multipolygons(SourceGeometry const& geometry) {
  if (!geometry.needs_multipolygon_fact()) return;
  auto const nonempty = geometry.nonempty_multipolygon();
  if (!nonempty.has_value())
    refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "unsealed mixed geometry storage facts");
  if (*nonempty)
    refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "MultiPolygon rows in a LineString mixture must be EMPTY");
}

Unpublished<cugeo_geometry_cudf_table> publish_geometry_source(cugeo_geometry_cudf_table* parent, NativeContextState& native,
    std::vector<SourceColumnMetadata> metadata, std::vector<SourceGeometry> geometries,
    ::cudf::size_type rows) {
  std::vector<ColumnPlan> plans;
  std::vector<std::optional<std::uint64_t>> nulls;
  std::vector<::cudf::column_view> views;
  auto const require_supported = [&](SourceGeometry const& geometry) {
    require_eager_geometry(geometry, metadata[geometry.ordinal()]);
    if (geometry.nonempty_multipolygon() == true)
      require_empty_mixed_multipolygons(geometry);
  };
  for (auto const& geometry : geometries) require_supported(geometry);
  auto counts = geometry_null_counts(native, geometries, rows);
  for (auto const& geometry : geometries) require_empty_mixed_multipolygons(geometry);
  for (std::size_t i = 0; i < metadata.size(); ++i) {
    auto& meta = metadata[i];
    auto const& geometry = geometries[i];
    auto const count = counts[i];
    meta.geometry_encoding = "NativeGeometry";
    meta.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
    if (meta.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
    meta.geometry_family_mask = (count == static_cast<std::uint64_t>(rows) || geometry.info().family_mask == 0) && meta.geometry_family_mask != 0
        ? meta.geometry_family_mask : geometry.info().family_mask;
    auto const axes_mask = geometry.info().axes_mask;
    meta.geometry_axes = axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ ? CUGEO_GEOMETRY_CUDF_AXES_XYZ
        : axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XYM ? CUGEO_GEOMETRY_CUDF_AXES_XYM
        : axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM ? CUGEO_GEOMETRY_CUDF_AXES_XYZM
        : axes_mask == 0 || axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY ? CUGEO_GEOMETRY_CUDF_AXES_XY : CUGEO_GEOMETRY_CUDF_AXES_ANY;
    meta.nullable = meta.nullable || count != 0;
    meta.type_digest = source_type_digest(meta);
    ColumnPlan plan;
    plan.kind = Kind::binary;
    plan.meta = std::move(meta);
    plans.push_back(std::move(plan));
    nulls.push_back(count);
    views.emplace_back(::cudf::data_type{::cudf::type_id::EMPTY}, rows, nullptr, nullptr, rows);
  }
  SourceTableStorage storage;
  storage.geometries = std::move(geometries);
  auto const& records = parent->metadata();
  auto const text = [&](TableTextIndex index) {
    return cugeo_geometry_cudf_bytes{records.text.data() + index.offset, index.size};
  };
  return Unpublished<cugeo_geometry_cudf_table>{publish(parent->context(), native, plans, std::move(views),
      std::vector<std::int64_t>(plans.size()), nulls, rows, std::move(storage), nullptr,
      text(records.input_id), text(records.row_domain_name))};
}

}

SourceGeometry retain_source_geometry(
    NativeContextState& native, std::size_t ordinal, ::cudf::column_view column,
    std::int64_t chars_bytes, std::int32_t srid, std::uint32_t family_mask,
    std::uint32_t axes, ::cuda::stream_ref stream, std::uint32_t decode_flags, bool record_labels) {
  auto kept = decode_source_wkb(native, ordinal, column, chars_bytes, srid, family_mask,
                                stream, native.input_resource(),
                                decode_flags | (axes == CUGEO_GEOMETRY_CUDF_AXES_XY ?
                                    std::uint32_t{CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY} : 0U), true, record_labels);
  return std::move(*kept);
}

std::pmr::vector<std::unique_ptr<::cudf::column>> normalize_geoarrow_device_columns(
    NativeContextState& native, std::span<ArrowSchema* const> fields,
    std::span<ArrowArray* const> arrays, std::pmr::memory_resource* resource) {
  if (fields.size() != arrays.size())
    refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native GeoArrow batch fields");
  if (fields.empty()) return std::pmr::vector<std::unique_ptr<::cudf::column>>{resource};
  void const* validity{};
  ArrowSchema schema{};
  schema.format = "+s";
  schema.n_children = static_cast<std::int64_t>(fields.size());
  schema.children = const_cast<ArrowSchema**>(fields.data());
  schema.release = [](ArrowSchema* value) { value->release = nullptr; };
  ArrowDeviceArray device{};
  device.array.length = arrays.front()->length;
  device.array.n_buffers = 1;
  device.array.buffers = &validity;
  device.array.n_children = schema.n_children;
  device.array.children = const_cast<ArrowArray**>(arrays.data());
  device.array.release = [](ArrowArray* value) { value->release = nullptr; };
  device.device_type = ARROW_DEVICE_CUDA;
  device.device_id = native.device_ordinal();
  BatchImport importer{native, schema, {}, 0, true};
  cugeo::geometry::cudf_interop::wait_on_unwind const drain{importer.stream()};
  importer.check(device, 0);
  importer.check_cuda_buffers(device);
  importer.append(device, true);
  return importer.finish_geoarrow_columns(resource);
}

}

// An incremental Arrow source registration (cugeo_geometry_cudf_table_import_arrow_begin).
// It retains its context, borrows its schema and copies the descriptor's
// names; `import` is the OPEN import, null once it is FAILED (`failure` its
// status, `failure_message` its NUL-terminated message) or FINISHED. The
// message is fixed storage because run_open saves it outside boundary(),
// in a noexcept function, where an allocation failure would end the process.
struct cugeo_geometry_cudf_arrow_import final {
  cugeo_geometry_cudf_context* context{};
  std::uint64_t creator_pid{};
  std::unique_ptr<cugeo::geometry::cudf::detail::BatchImport> import;
  std::string input_id;
  std::string row_domain_name;
  cugeo_geometry_cudf_status failure{CUGEO_GEOMETRY_CUDF_SUCCESS};
  std::array<char, CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES> failure_message{};
  bool finished{};
};

namespace cugeo::geometry::cudf::detail {
namespace {

NativeContextState& native_state(cugeo_geometry_cudf_context* context) {
  auto* native = static_cast<NativeContextState*>(context->native_state());
  if (native == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Arrow source context");
  return *native;
}


// Frees `handle`'s open import: its pieces, once the stream has passed every
// read of them, and their charge. When the context cannot be entered or the
// stream fails, the pieces are abandoned and the context quarantined.
void retire_import(cugeo_geometry_cudf_arrow_import& handle) noexcept {
  if (handle.import == nullptr) return;
  auto& native = *static_cast<NativeContextState*>(handle.context->native_state());
  try {
    auto scope = native.primary_scope();
    require_cuda(cudaStreamSynchronize(handle.import->stream().get()),
                 "retire an Arrow source import");
    handle.import.reset();
    scope.finish();
  } catch (...) {
    native.quarantine_pending_work();
    (void)handle.import.release();
  }
}

// Runs `call` on the OPEN import `handle` as a call on its context: a failure
// makes the import FAILED with the call's status and message and frees its
// pieces. A FAILED import returns its failure again; a FINISHED one is
// CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT.
template <class Call>
cugeo_geometry_cudf_status run_open(cugeo_geometry_cudf_arrow_import* handle, cugeo_geometry_cudf_diagnostic* diagnostic,
                      Call&& call) noexcept {
  if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  auto local = cugeo_geometry_cudf_diagnostic{};
  local.struct_size = sizeof(cugeo_geometry_cudf_diagnostic);

  auto entered = false;
  auto const status = boundary(&local, [&] {
    if (handle == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null Arrow source import");
    if (handle->creator_pid != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Arrow source import process");
    if (handle->failure != CUGEO_GEOMETRY_CUDF_SUCCESS)
      throw StatusError(handle->failure, handle->failure_message.data());
    if (handle->finished)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "the Arrow source import is finished");
    entered = true;
    auto scope = native_state(handle->context).primary_scope();
    call(*handle);
    scope.finish();
  });
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS && entered) {
    handle->failure = status;
    static_assert(sizeof(local.message) == std::tuple_size_v<decltype(handle->failure_message)>);
    std::memcpy(handle->failure_message.data(), local.message, sizeof(local.message));
    retire_import(*handle);
  }
  return finish(diagnostic, status, local.message);
}

}

cugeo_geometry_cudf_status runtime_table_import_arrow_begin(cugeo_geometry_cudf_context* context,
                                              cugeo_geometry_cudf_arrow_import_begin_desc const* descriptor,
                                              cugeo_geometry_cudf_arrow_import** output,
                                              cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr || descriptor == nullptr || output == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow source import");
    if (context->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Arrow source import process");
    require_header(*descriptor, "Arrow source import ABI");
    if (!reserved_zero(descriptor->reserved, 4))
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "Arrow source import reserved fields");
    if (descriptor->schema == nullptr ||
        (descriptor->geometry_count != 0 && descriptor->geometries == nullptr))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow source import descriptor");
    auto& native = native_state(context);
    auto handle = std::make_unique<cugeo_geometry_cudf_arrow_import>();
    handle->context = context;
    handle->creator_pid = context->creator_pid();
    auto const copy = [](cugeo_geometry_cudf_bytes value) {
      return value.size == 0 ? std::string{}
                             : std::string{reinterpret_cast<char const*>(value.data), value.size};
    };
    handle->input_id = copy(descriptor->input_id);
    handle->row_domain_name = copy(descriptor->row_domain_name);
    handle->import = std::make_unique<BatchImport>(
        native, *static_cast<ArrowSchema const*>(descriptor->schema),
        std::span<cugeo_geometry_cudf_arrow_geometry_declaration const>{
            descriptor->geometries, static_cast<std::size_t>(descriptor->geometry_count)},
        CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY);
    context->retain();
    *output = handle.release();
  });
}

cugeo_geometry_cudf_status runtime_table_import_arrow_append(cugeo_geometry_cudf_arrow_import* handle, void const* batch,
                                               cugeo_geometry_cudf_cuda_access const* access,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return run_open(handle, diagnostic, [&](cugeo_geometry_cudf_arrow_import& open) {
    if (batch == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null Arrow batch");
    auto& import = *open.import;
    auto const& device = *static_cast<ArrowDeviceArray const*>(batch);
    import.check(device, import.checked());
    cugeo::geometry::cudf_interop::wait_on_unwind const drain{import.stream()};
    if (device.device_type == ARROW_DEVICE_CUDA) {
      if (access == nullptr)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "a CUDA Arrow batch needs its access");
      import.check_cuda_buffers(device);
      import.wait_for(*access);
    }
    import.append(device, false);
  });
}

cugeo_geometry_cudf_status runtime_table_import_arrow_finish(cugeo_geometry_cudf_arrow_import* handle, cugeo_geometry_cudf_table** output,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (output != nullptr) *output = nullptr;
  Unpublished<cugeo_geometry_cudf_table> table;
  auto const status = run_open(handle, diagnostic, [&](cugeo_geometry_cudf_arrow_import& open) {
    if (output == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null table output");
    auto const text = [](std::string const& value) {
      return cugeo_geometry_cudf_bytes{
          value.empty() ? nullptr : reinterpret_cast<std::uint8_t const*>(value.data()),
          value.size()};
    };
    table = Unpublished<cugeo_geometry_cudf_table>{open.import->finish(open.context, nullptr,
                                                         text(open.input_id),
                                                         text(open.row_domain_name))};
    open.import.reset();
    open.finished = true;
  });
  if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) table.publish(output);
  return status;
}

void runtime_arrow_import_release(cugeo_geometry_cudf_arrow_import* handle) noexcept {
  if (handle == nullptr || handle->creator_pid != current_process_id()) return;
  retire_import(*handle);
  auto* context = handle->context;
  delete handle;
  context->release();
}

cugeo_geometry_cudf_status runtime_table_import_arrow(cugeo_geometry_cudf_context* context,
                                        cugeo_geometry_cudf_arrow_table_import_desc const* descriptor,
                                        cugeo_geometry_cudf_table** output,
                                        cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr || descriptor == nullptr || output == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow source registration");
    if (context->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Arrow source registration process");
    require_header(*descriptor, "Arrow source registration ABI");
    if (descriptor->reserved0 != 0 || !reserved_zero(descriptor->reserved, 2))
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "Arrow source registration reserved fields");
    if ((descriptor->flags & ~static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY)) != 0)
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "unknown Arrow source registration flags");
    auto const arrow = descriptor->schema != nullptr;
    if (arrow == (descriptor->result != nullptr) ||
        (arrow && (descriptor->batch_count == 0 ? descriptor->batches != nullptr
                                                 : descriptor->batches == nullptr ||
                                                       descriptor->batch_access == nullptr)) ||
        (!arrow && (descriptor->batch_count != 0 || descriptor->batches != nullptr)) ||
        (arrow && descriptor->storage_owner == nullptr) ||
        (!arrow && descriptor->storage_owner != nullptr) ||
        (descriptor->geometry_count != 0 && descriptor->geometries == nullptr) ||
        (descriptor->geometry_crs_count != 0 &&
         (descriptor->geometry_crs == nullptr || arrow)))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow source registration descriptor");
    if (descriptor->storage_owner != nullptr && !external_owner_usable(descriptor->storage_owner))
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Arrow source storage owner process");
    context->retain();
    struct Retained final {
      cugeo_geometry_cudf_context* value;
      ~Retained() { value->release(); }
    } retained{context};
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Arrow source context");
    auto scope = native->primary_scope();
    Unpublished<cugeo_geometry_cudf_table> table{arrow ? import_batches(context, *native, *descriptor)
                                         : import_result(context, *native, *descriptor)};
    scope.finish();
    table.publish(output);
  });
}

namespace {

// The selection of cugeo_geometry_cudf_table_select_source_columns over the source rows
// `rows`, or with `rows` null that of
// cugeo_geometry_cudf_table_select_source_columns_zero_rows: the same fields and statuses,
// of zero rows under fresh identities, owning one empty column per field and
// retaining nothing of `table`.
void select_source_columns(cugeo_geometry_cudf_table* table, std::uint64_t const* ordinals, std::uint64_t count,
                           cugeo_geometry_cudf_parquet_row_range const* rows, cugeo_geometry_cudf_table** output) {
  if (table == nullptr || output == nullptr || (count != 0 && ordinals == nullptr) ||
      table->creator_pid() != current_process_id())
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "select source columns");
  auto const zero_rows = rows == nullptr;
  if (!zero_rows && (rows->struct_size != sizeof(*rows)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "selected source row range ABI");
  if (!zero_rows && !reserved_zero(rows->reserved, std::size(rows->reserved)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "selected source row range reserved");
  auto* state = static_cast<NativeTableState*>(table->native_state());
  auto const* source = state ? state->source_metadata() : nullptr;
  if (source == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "select from a source table");
  auto* context = table->context();
  auto* native = static_cast<NativeContextState*>(context->native_state());
  if (native == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "selection context");
  auto const& parent = table->metadata();
  if (!zero_rows &&
      (rows->first_row > parent.row_count || rows->row_count > parent.row_count - rows->first_row))
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "selected source rows outside the source table");
  // The parent's rows fit size_type, so the range does too.
  auto const first = zero_rows ? ::cudf::size_type{0} : static_cast<::cudf::size_type>(rows->first_row);
  auto const selected_rows =
      zero_rows ? ::cudf::size_type{0} : static_cast<::cudf::size_type>(rows->row_count);
  auto const whole = !zero_rows && rows->row_count == parent.row_count;
  std::vector<bool> seen(source->columns.size());
  SourceTableMetadata selected;
  selected.source_row_count = static_cast<std::uint64_t>(selected_rows);
  if (!zero_rows && source->filtered) {
    if (source->source_rows.size() != parent.row_count)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "filtered source row domain");
    selected.filtered = true;
    selected.dataset_row_count = source->dataset_row_count;
    selected.source_rows_owner = source->source_rows_owner;
    selected.source_rows = source->source_rows.subspan(rows->first_row, rows->row_count);
  } else if (!zero_rows && (source->row_range || !whole)) {
    selected.row_range = true;
    selected.dataset_row_count = source->row_range ? source->dataset_row_count : parent.row_count;
    selected.first_source_row =
        (source->row_range ? source->first_source_row : 0) + rows->first_row;
  }
  std::vector<NativeOrdinaryField> fields;
  SourceTableStorage storage;
  std::vector<std::unique_ptr<::cudf::column>> empty;
  auto scope = native->primary_scope();
  auto const stream =
      ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
  // Rows of a column with some but not all rows NULL count their NULLs on
  // the device: one word per such column, read once.
  std::vector<std::size_t> counted;
  for (std::uint64_t at = 0; at < count; ++at) {
    auto const ordinal = ordinals[at];
    if (ordinal >= source->columns.size() || seen[ordinal])
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "selected source column ordinal");
    seen[ordinal] = true;
    auto const& column = source->columns[ordinal];
    auto const& field = state->fields()[ordinal];
    if (field.unrepresented)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        column_label(column.name) +
                            " has a type with no native column representation");
    if (field.storage_released)
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "selected column storage was released");
    selected.columns.push_back(column);
    auto const field_id = static_cast<std::uint32_t>(at + 1);
    if (zero_rows) {
      // A decoded column is selected as the ISO WKB its export would hold.
      empty.push_back(::cudf::make_empty_column(
          field.decoded ? ::cudf::data_type{::cudf::type_id::STRING} : field.view.type()));
      continue;
    }
    if (parquet_geoarrow_family(column)) {
      if (auto const* original = state->source_geometry(ordinal))
        storage.geometries.push_back(
            select_original_geometry(*native, *original, at, first, selected_rows));
    }
    if (field.decoded) {
      auto const* kept = state->source_geometry(ordinal);
      if (kept == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "decoded source column");
      auto exported = export_source_geometry(*native, *kept, first, selected_rows);
      fields.push_back(field_of(field_id, column, exported.view, exported.payload_bytes));
      storage.owned_bytes += static_cast<std::uint64_t>(exported.owned->alloc_size());
      storage.columns.push_back(std::move(exported.owned));
      continue;
    }
    auto copy = field;
    copy.field_id = field_id;
    if (!whole) {
      auto const all_null = field.null_count == static_cast<std::uint64_t>(field.view.size());
      if (field.null_count != 0 && !all_null && selected_rows != 0)
        counted.push_back(fields.size());
      copy.null_count = all_null ? static_cast<std::uint64_t>(selected_rows) : 0;
      copy.view = rows_of(field.view, first, selected_rows, copy.null_count);
    }
    fields.push_back(copy);
  }
  if (zero_rows) {
    // Each empty text or binary column gets the one zero offset a borrowed
    // view of it addresses: four bytes, whatever the source's rows. It is
    // written on the execution stream, the producer stream every borrowed
    // view names, so its readers are ordered after it without a host wait.
    auto columns = attach_empty_text_offsets(std::make_unique<::cudf::table>(std::move(empty)),
                                             stream, native->input_resource())
                       ->release();
    for (std::size_t at = 0; at < columns.size(); ++at) {
      fields.push_back(field_of(static_cast<std::uint32_t>(at + 1), selected.columns[at],
                                columns[at]->view(), 0));
      storage.owned_bytes += static_cast<std::uint64_t>(columns[at]->alloc_size());
      storage.columns.push_back(std::move(columns[at]));
    }
  }
  if (!counted.empty()) {
    std::vector<std::int64_t> nulls(counted.size());
    cugeo::geometry::cudf_interop::wait_on_unwind const drain{stream};
    rmm::device_buffer words{counted.size() * sizeof(std::int64_t), stream,
                             native->input_resource()};
    auto* device = static_cast<std::int64_t*>(words.data());
    for (std::size_t at = 0; at < counted.size(); ++at) {
      auto const& view = fields[counted[at]].view;
      arrow_import::count_nulls(view.null_mask(), view.offset(), view.size(), device + at, stream,
                                native->input_resource());
    }
    require_cuda(cudaMemcpyAsync(nulls.data(), device, words.size(), cudaMemcpyDeviceToHost,
                                 stream.get()),
                 "read selected null counts");
    require_cuda(cudaStreamSynchronize(stream.get()), "count selected nulls");
    for (std::size_t at = 0; at < counted.size(); ++at) {
      auto& field = fields[counted[at]];
      field.null_count = static_cast<std::uint64_t>(nulls[at]);
      field.view = rows_of(field.view, 0, field.view.size(), field.null_count);
    }
  }
  cugeo_geometry_cudf_external_owner* owner = nullptr;
  if (!zero_rows) owner = create_table_alias_owner(table, context->memory_resource());
  struct Release final {
    cugeo_geometry_cudf_external_owner* value;
    ~Release() {
      if (value != nullptr) release_external_owner(value);
    }
  } release{owner};
  TablePreflight preflight{std::pmr::get_default_resource()};
  auto const text = [&](TableTextIndex index) {
    return std::string_view{reinterpret_cast<char const*>(parent.text.data()) + index.offset,
                            index.size};
  };
  preflight.row_count = static_cast<std::uint64_t>(selected_rows);
  preflight.input_id = append_text(preflight, text(parent.input_id));
  preflight.row_domain_name = append_text(preflight, text(parent.row_domain_name));
  preflight.table_version = whole ? parent.table_version : next_identity();
  preflight.table_owner = whole ? parent.table_owner : next_identity();
  preflight.row_domain_version = whole ? parent.row_domain_version : next_identity();
  preflight.row_domain_owner = whole ? parent.row_domain_owner : next_identity();
  for (std::uint64_t at = 0; at < count; ++at) {
    auto record = parent.columns[ordinals[at]];
    auto const& column = selected.columns[at];
    record.field_id = static_cast<std::uint32_t>(at + 1);
    record.field_name = append_text(preflight, column.name);
    record.storage_owner_handle = reinterpret_cast<std::uintptr_t>(owner);
    if (!whole) {
      record.row_count = static_cast<std::uint64_t>(selected_rows);
      record.column_version = next_identity();
      record.column_owner = preflight.table_owner;
    }
    preflight.field_index.emplace(record.field_id, TableFieldIndexEntry{false, at});
    preflight.columns.push_back(record);
  }
  auto selection = adopt_source_table(*native, selected_rows, std::move(selected),
                                      std::move(fields), std::move(storage));
  Unpublished<cugeo_geometry_cudf_table> copy{copy_native_table(context, preflight, std::move(selection))};
  scope.finish();
  copy.publish(output);
}

}

cugeo_geometry_cudf_status runtime_table_select_source_columns(cugeo_geometry_cudf_table* table, std::uint64_t const* ordinals,
                                                 std::uint64_t count,
                                                 cugeo_geometry_cudf_parquet_row_range const* rows,
                                                 cugeo_geometry_cudf_table** output,
                                                 cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (rows == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "select source columns");
    select_source_columns(table, ordinals, count, rows, output);
  });
}

cugeo_geometry_cudf_status runtime_table_select_source_columns_zero_rows(cugeo_geometry_cudf_table* table,
                                                           std::uint64_t const* ordinals,
                                                           std::uint64_t count,
                                                           cugeo_geometry_cudf_table** output,
                                                           cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic,
                  [&] { select_source_columns(table, ordinals, count, nullptr, output); });
}

cugeo_geometry_cudf_status runtime_table_factorize_geometry(
    cugeo_geometry_cudf_table* table, std::uint64_t const* ordinals, std::uint64_t count,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (table == nullptr || output == nullptr || ordinals == nullptr || count == 0 ||
        table->creator_pid() != current_process_id())
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry factorization source or columns");
    auto* state = static_cast<NativeTableState*>(table->native_state());
    auto const* source = state ? state->source_metadata() : nullptr;
    if (source == nullptr || count > source->columns.size())
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry factorization source columns");
    std::vector<bool> seen(source->columns.size());
    for (std::uint64_t at = 0; at < count; ++at) {
      auto const ordinal = ordinals[at];
      if (ordinal >= source->columns.size() || seen[ordinal])
        refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry factorization column ordinal");
      seen[ordinal] = true;
      auto const& column = source->columns[ordinal];
      if (!column.geometry || column.geometry_axes != CUGEO_GEOMETRY_CUDF_AXES_XY ||
          !source_geometry_families_valid(column.geometry_family_mask) ||
          (table->metadata().row_count != 0 && state->source_geometry(ordinal) == nullptr))
        refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry factorization requires retained XY Point or polygonal values");
    }
    auto* context = table->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr) refuse(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "geometry factorization context");
    auto scope = native->primary_scope();
    auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
    auto const mr = native->input_resource();
    if (table->metadata().row_count >= std::uint64_t{std::numeric_limits<::cudf::size_type>::max()})
      refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry factorization rows exceed libcudf string offsets");
    auto const rows = static_cast<::cudf::size_type>(table->metadata().row_count);
    std::vector<ColumnPlan> plans(count);
    std::vector<::cudf::column_view> views;
    SourceTableStorage storage;
    storage.columns.resize(count);
    constexpr auto kWords = CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS + 1;
    constexpr auto kLongest = CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS;
    rmm::device_buffer outcomes{rows == 0 ? 0 : count * kWords * sizeof(std::uint64_t), stream, mr};
    std::vector<std::uint64_t> facts(rows == 0 ? 0 : count * kWords);
    struct Pending final {
      std::uint64_t column;
      std::unique_ptr<cugeo::geometry::cudf_interop::geometry_export> exported;
    };
    std::vector<Pending> pending;
    pending.reserve(count);
    cugeo::geometry::cudf_interop::wait_on_unwind const drain{stream};
    if (rows != 0)
      require_cuda(cudaMemsetAsync(outcomes.data(), 0, outcomes.size(), stream.get()),
                   "initialize geometry factorization outcomes");
    auto* const words = static_cast<std::uint64_t*>(outcomes.data());
    for (std::uint64_t at = 0; at < count; ++at) {
      auto& plan = plans[at];
      plan.kind = Kind::fixed;
      plan.type = ::cudf::data_type{::cudf::type_id::INT32};
      plan.width = 4;
      plan.meta.name = source->columns[ordinals[at]].name;
      plan.meta.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT32;
      plan.meta.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      plan.meta.nullable = true;
      finish_type(plan);
      if (rows == 0) storage.columns[at] = ::cudf::make_empty_column(::cudf::type_id::INT32);
    }
    std::uint64_t next{};
    bool single_retry{};
    auto const flush = [&] {
      auto const first = pending.front().column;
      auto completed = first;
      auto const read = [&] {
        require_cuda(cudaMemcpyAsync(facts.data() + first * kWords, words + first * kWords,
                                     pending.size() * kWords * sizeof(std::uint64_t),
                                     cudaMemcpyDeviceToHost, stream.get()), "read geometry factorization outcomes");
        require_cuda(cudaStreamSynchronize(stream.get()), "complete geometry factorization outcomes");
      };
      auto report = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
      auto const status = boundary(&report, [&] {
        read();
        std::vector<std::unique_ptr<::cudf::scalar>> longest;
        for (auto const& item : pending) {
          auto const at = item.column * kWords;
          if (facts[at + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE] != 0) {
            auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
            auto const failure = cugeo_geometry_cuda_stream_failure_status(facts[at + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE],
                                                             &diagnostic);
            raise_geometry_export_failure(failure, diagnostic);
          }
          auto const written = item.exported->written_wkb();
          auto const nulls = facts[at + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT];
          auto const payload = facts[at + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES];
          if (nulls > static_cast<std::uint64_t>(rows) || payload > written.buffers[2].bytes)
            refuse(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry factorization export outcome");
          // Int64 offsets admit a large column; each libcudf string still has a bounded length.
          if (payload <= std::uint64_t{std::numeric_limits<::cudf::size_type>::max()}) continue;
          auto const* offsets = static_cast<std::int64_t const*>(item.exported->array().buffers[1]);
          ::cudf::column_view const starts{::cudf::data_type{::cudf::type_id::INT64}, rows, offsets, nullptr, 0};
          ::cudf::column_view const ends{::cudf::data_type{::cudf::type_id::INT64}, rows, offsets + 1, nullptr, 0};
          auto lengths = ::cudf::binary_operation(ends, starts, ::cudf::binary_operator::SUB,
                                                ::cudf::data_type{::cudf::type_id::INT64}, stream, mr);
          longest.push_back(::cudf::reduce(lengths->view(),
              *::cudf::make_max_aggregation<::cudf::reduce_aggregation>(),
              ::cudf::data_type{::cudf::type_id::INT64}, stream, mr));
          auto const* value = static_cast<::cudf::numeric_scalar<std::int64_t> const&>(*longest.back()).data();
          require_cuda(cudaMemcpyAsync(words + at + kLongest, value, sizeof(std::int64_t),
                                       cudaMemcpyDeviceToDevice, stream.get()), "collect geometry WKB row bounds");
        }
        if (!longest.empty()) {
          read();
          for (auto const& item : pending)
            if (facts[item.column * kWords + kLongest] >
                std::uint64_t{std::numeric_limits<::cudf::size_type>::max()})
              refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "a geometry WKB row exceeds the libcudf string limit");
        }
        for (auto const& item : pending) {
          auto array = item.exported->array();
          array.null_count = static_cast<std::int64_t>(facts[item.column * kWords + CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT]);
          auto const bytes = cugeo::geometry::cudf_interop::export_wkb_view(array, ::cudf::type_id::INT64);
          auto dictionary = ::cudf::dictionary::encode(bytes, plans[item.column].type, stream, mr);
          auto const nulls = dictionary->null_count();
          auto contents = dictionary->release();
          auto labels = std::move(contents.children[::cudf::dictionary_column_view::indices_column_index]);
          labels->set_null_mask(std::move(*contents.null_mask), nulls);
          storage.columns[item.column] = std::move(labels);
          completed = item.column + 1;
        }
      });
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS && (!status_exhausts_resources(status) || pending.size() == 1))
        throw StatusError(status, report.message, report.reason);
      require_cuda(cudaStreamSynchronize(stream.get()), "complete geometry factorization reads");
      pending.clear();
      // Retrying one uncompleted column alone cannot repeat an unchanged failed batch.
      single_retry = status != CUGEO_GEOMETRY_CUDF_SUCCESS;
      if (single_retry) next = completed;
    };
    while (rows != 0 && (next < count || !pending.empty())) {
      if (next == count) {
        flush();
        continue;
      }
      std::unique_ptr<cugeo::geometry::cudf_interop::geometry_export> exported;
      auto report = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
      auto const status = boundary(&report, [&] {
        exported = std::make_unique<cugeo::geometry::cudf_interop::geometry_export>();
        auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        auto const result = exported->enqueue_wkb(
            native->spatial_context(), state->source_geometry(ordinals[next])->geometry(), CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, 0,
            static_cast<std::uint64_t>(rows), reinterpret_cast<CUstream>(stream.get()),
            words + next * kWords, {}, &diagnostic);
        if (result != CUGEO_GEOMETRY_CUDA_SUCCESS) raise_geometry_export_failure(result, diagnostic);
      });
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        if (!status_exhausts_resources(status) || pending.empty())
          throw StatusError(status, report.message, report.reason);
        flush();
        continue;
      }
      pending.push_back({next++, std::move(exported)});
      if (single_retry) flush();
    }
    for (auto const& column : storage.columns) {
      views.push_back(column->view());
      storage.owned_bytes += static_cast<std::uint64_t>(column->alloc_size());
    }
    auto const& parent = table->metadata();
    auto const text = [&](TableTextIndex index) {
      return cugeo_geometry_cudf_bytes{parent.text.data() + index.offset, index.size};
    };
    Unpublished<cugeo_geometry_cudf_table> keys{publish(context, *native, plans, std::move(views),
        std::vector<std::int64_t>(count), std::vector<std::optional<std::uint64_t>>(count),
        rows, std::move(storage), nullptr, text(parent.input_id), text(parent.row_domain_name))};
    scope.finish();
    keys.publish(output);
  });
}

cugeo_geometry_cudf_status runtime_table_geometry_source(cugeo_geometry_cudf_table* table, std::uint64_t const* ordinals,
    std::uint64_t count, cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (table == nullptr || output == nullptr || (count != 0 && ordinals == nullptr) ||
        table->creator_pid() != current_process_id()) refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry source selection");
    auto* state = static_cast<NativeTableState*>(table->native_state());
    auto const* source = state ? state->source_metadata() : nullptr;
    if (source == nullptr || count == 0) refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry source columns");
    auto& native = native_state(table->context());
    auto scope = native.primary_scope();
    auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native.execution_stream())};
    std::vector<SourceColumnMetadata> metadata;
    std::vector<SourceGeometry> geometries;
    std::unordered_set<std::uint64_t> selected;
    for (std::uint64_t i = 0; i < count; ++i) {
      auto const ordinal = ordinals[i];
      if (ordinal >= source->columns.size() || !selected.insert(ordinal).second)
        refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry source ordinal");
      auto meta = source->columns[ordinal];
      if (!meta.geometry)
        refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry source requires declared geometry");
      auto const record_srid = meta.geometry_encoding == "WKB" &&
                               meta.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL;
      if (meta.geometry_family_mask == 0)
        meta.geometry_family_mask = table->metadata().columns[ordinal].wkb_declared_family_mask;
      auto const* kept = state->source_geometry(ordinal);
      if (kept != nullptr) {
        cugeo_geometry_cuda_geometry_retain(kept->geometry());
        geometries.emplace_back(i, kept->geometry(), kept->info(), kept->report(),
                                 kept->kind(), kept->flags(), kept->srid(), kept->nonempty_multipolygon());
      } else if (table->metadata().row_count == 0 && state->fields()[ordinal].decoded) {
        auto descriptor = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
        descriptor.kind = meta.geometry_family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
        descriptor.coordinate_stride_bytes = 32;
        descriptor.identity = cugeo::geometry::cudf_interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, meta.geometry_srid);
        static constexpr std::uint64_t zero{};
        if (descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION) {
          descriptor.row_parts = descriptor.part_rings = descriptor.ring_coordinates = &zero;
          descriptor.row_parts_bytes = descriptor.part_rings_bytes = descriptor.ring_coordinates_bytes = sizeof(zero);
        }
        cugeo_geometry_cuda_geometry* raw{};
        auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
        auto const status = cugeo_geometry_cuda_geometry_upload(native.spatial_context(), &descriptor, &raw, &diagnostic);
        cugeo::geometry::cuda::geometry empty{raw};
        if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "retain empty source geometry");
        auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
        auto const inspected = cugeo_geometry_cuda_geometry_get_info(native.spatial_context(), raw, &info, &diagnostic);
        if (inspected != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(inspected, diagnostic, "inspect empty source geometry");
        geometries.emplace_back(i, empty.release(), info, std::nullopt, CUGEO_GEOMETRY_CUDA_ANY,
                                 CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY, meta.geometry_srid);
      } else {
        auto const view = state->fields()[ordinal].view;
        auto const bytes = parquet_byte_span(view, true, stream);
        auto geometry = retain_source_geometry(native, i, view, bytes.chars_bytes,
            meta.geometry_srid, meta.geometry_family_mask, meta.geometry_axes, stream,
            record_srid ? std::uint32_t{CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID} : 0U,
            !record_srid && meta.geometry_record_labels);
        geometries.push_back(std::move(geometry));
      }
      auto const& info = geometries.back().info();
      if (record_srid && info.identity.srid != 0) {
        meta.geometry_srid = info.identity.srid;
        meta.geometry_crs_state = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER;
        meta.geometry_crs_format = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_POSTGIS_SRID;
        resolve_source_srid(meta);
      }
      require_eager_geometry(geometries.back(), meta);
      if (geometries.back().nonempty_multipolygon() == true)
        require_empty_mixed_multipolygons(geometries.back());
      metadata.push_back(std::move(meta));
    }
    auto result = publish_geometry_source(table, native, std::move(metadata), std::move(geometries),
        static_cast<::cudf::size_type>(table->metadata().row_count));
    scope.finish();
    result.publish(output);
  });
}

GeometryOccurrenceMap validate_geometry_occurrence_map(
    cugeo_geometry_cudf_table* table, cugeo_geometry_cudf_table_info const* expected, void const* schema_record,
    void const* array_record, std::optional<std::uint64_t> ordinal) {
    if (table == nullptr || expected == nullptr || schema_record == nullptr ||
        array_record == nullptr || table->creator_pid() != current_process_id())
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry occurrence map records");
    require_header(*expected, "geometry map source ABI");
    if (!reserved_zero(expected->reserved, std::size(expected->reserved)))
      refuse(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "geometry map source reserved fields");
    auto const& parent = table->metadata();
    auto const same = [](cugeo_geometry_cudf_identity a, cugeo_geometry_cudf_identity b) {
      return a.hi == b.hi && a.lo == b.lo;
    };
    if (expected->row_count != parent.row_count ||
        expected->column_count != parent.columns.size() ||
        !same(expected->table_owner, parent.table_owner) ||
        !same(expected->table_version, parent.table_version) ||
        !same(expected->row_domain_owner, parent.row_domain_owner) ||
        !same(expected->row_domain_version, parent.row_domain_version))
      refuse(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "geometry occurrence map source identity or extent");
    auto const& device = geometry_occurrence_array(schema_record, array_record);
    auto const& array = device.array;
    auto* state = static_cast<NativeTableState*>(table->native_state());
    auto const* source = state ? state->source_metadata() : nullptr;
    auto* context = table->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (source == nullptr || native == nullptr || source->columns.empty())
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry map source storage");
    require_rows(*native, array.length);
    if (array.offset > INT64_MAX / 8 - array.length)
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry occurrence map offset exceeds the addressable extent");
    if (device.device_id != native->device_ordinal())
      refuse(CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, "geometry occurrence map device");
    if (ordinal && *ordinal >= source->columns.size())
      refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry occurrence source ordinal");
    auto const first = static_cast<std::size_t>(ordinal.value_or(0));
    auto const end = ordinal ? first + 1 : source->columns.size();
    for (auto i = first; i < end; ++i) {
      auto const& column = source->columns[i];
      if (!column.geometry || column.geometry_axes != CUGEO_GEOMETRY_CUDF_AXES_XY)
        refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrence maps require XY geometry columns");
      if (ordinal && !source_geometry_families_valid(column.geometry_family_mask))
        refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrence views require XY Point or polygonal columns");
      auto const empty_geometry = parent.row_count == 0;
      if (state->source_geometry(i) == nullptr && !empty_geometry)
        refuse(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry occurrence maps require decoded geometry columns");
      if (auto const* kept = state->source_geometry(i)) {
        require_eager_geometry(*kept, column);
        require_empty_mixed_multipolygons(*kept);
      }
    }
    return {state, source, native, &device};
}

cugeo_geometry_cudf_status runtime_table_validate_geometry_occurrences(
    cugeo_geometry_cudf_table* table, cugeo_geometry_cudf_table_info const* expected, std::uint64_t ordinal,
    void const* schema, void const* array, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    auto checked = validate_geometry_occurrence_map(table, expected, schema, array, ordinal);
    auto& native = *checked.native;
    auto const& device = *checked.device;
    auto const& map = device.array;
    auto scope = native.primary_scope();
    auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native.execution_stream())};
    cugeo::geometry::cudf_interop::wait_on_unwind retire{stream};
    auto const* rows = geometry_occurrence_storage(native, table->context()->info(),
        map.buffers[1], map.offset, map.length);
    if (device.sync_event != nullptr) {
      auto const status = cuStreamWaitEvent(reinterpret_cast<CUstream>(stream.get()), *static_cast<CUevent const*>(device.sync_event), 0);
      if (status != CUDA_SUCCESS)
        refuse(cuda_status_class(status, CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH), "geometry map event wait");
    }
    if (!geometry_occurrence_rows_in_range(static_cast<std::uint64_t const*>(rows),
            map.length, expected->row_count, stream, native.input_resource()))
      refuse(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "geometry occurrence position outside source extent");
    scope.finish();
  });
}

cugeo_geometry_cudf_status runtime_table_gather_geometry(
    cugeo_geometry_cudf_table* table, cugeo_geometry_cudf_table_info const* expected, void const* schema_record,
    void const* array_record, cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!output) refuse(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry occurrence map records");
    auto checked = validate_geometry_occurrence_map(table, expected, schema_record, array_record);
    auto* native = checked.native;
    auto* state = checked.state;
    auto const* source = checked.source;
    auto const& device = *checked.device;
    auto const& array = device.array;
    auto scope = native->primary_scope();
    auto const stream = native->execution_stream();
    if (device.sync_event != nullptr) {
      auto const status = cuStreamWaitEvent(stream, *static_cast<CUevent const*>(device.sync_event), 0);
      if (status != CUDA_SUCCESS)
        refuse(cuda_status_class(status, CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH), "geometry map event wait");
    }
    std::vector<SourceGeometry> geometries;
    std::vector<SourceColumnMetadata> metadata = source->columns;
    for (std::size_t i = 0; i < source->columns.size(); ++i) {
      auto const* kept = state->source_geometry(i);
      cugeo::geometry::cuda::geometry empty;
      auto const& column = source->columns[i];
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      if (kept == nullptr) {
        auto descriptor = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
        descriptor.kind = column.geometry_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
        descriptor.coordinate_stride_bytes = 32;
        descriptor.identity = cugeo::geometry::cudf_interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, column.geometry_srid);
        static constexpr std::uint64_t zero{};
        if (descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION) {
          descriptor.row_parts = descriptor.part_rings = descriptor.ring_coordinates = &zero;
          descriptor.row_parts_bytes = descriptor.part_rings_bytes = descriptor.ring_coordinates_bytes = sizeof(zero);
        }
        cugeo_geometry_cuda_geometry* raw{};
        auto const status = cugeo_geometry_cuda_geometry_upload(native->spatial_context(), &descriptor, &raw, &diagnostic);
        empty.reset(raw);
        if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "retain empty source geometry");
      }
      auto selection = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
      selection.count = static_cast<std::uint64_t>(array.length);
      selection.rows = array.length == 0 ? nullptr :
          static_cast<std::uint64_t const*>(array.buffers[1]) + array.offset;
      selection.rows_bytes = selection.count * sizeof(std::uint64_t);
      selection.identity = cugeo::geometry::cudf_interop::geometry_identity(
          kept == nullptr ? std::uint32_t{CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING} : kept->info().identity.assurance,
          column.geometry_srid);
      if (kept != nullptr) selection.identity.srid_mode=kept->info().identity.srid_mode;
      selection.cuda_context = native->cuda_context();
      selection.producer_stream = stream;
      selection.device_ordinal = native->device_ordinal();
      cugeo_geometry_cuda_geometry* raw{};
      auto* input = kept == nullptr ? empty.get() : kept->geometry();
      auto const status = cugeo_geometry_cuda_geometry_gather_device(native->spatial_context(), &input, 1,
                                                       &selection, &raw, nullptr, &diagnostic);
      cugeo::geometry::cuda::geometry gathered{raw};
      if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        throw StatusError(map_decode_status(status),
                          spatial_diagnostic_message(diagnostic, "gather geometry occurrences"));
      auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
      auto const inspected = cugeo_geometry_cuda_geometry_get_info(native->spatial_context(), gathered.get(), &info, &diagnostic);
      if (inspected != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(inspected, diagnostic, "inspect gathered geometry");
      geometries.emplace_back(i, gathered.release(), info, std::nullopt, CUGEO_GEOMETRY_CUDA_ANY,
                               CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY, column.geometry_srid,
                               kept == nullptr ? std::nullopt : kept->nonempty_multipolygon());
    }
    auto gathered = publish_geometry_source(table, *native, std::move(metadata),
                                            std::move(geometries), array.length);
    scope.finish();
    gathered.publish(output);
  });
}

cugeo_geometry_cudf_status runtime_table_get_source_geometry(cugeo_geometry_cudf_table* table, std::uint64_t ordinal,
                                               cugeo_geometry_cudf_source_geometry_info* output,
                                               void** geometry, void* geometry_info,
                                               void* decode_report,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (geometry != nullptr) *geometry = nullptr;
  return boundary(diagnostic, [&] {
    if (table == nullptr || output == nullptr || geometry == nullptr || geometry_info == nullptr ||
        decode_report == nullptr || table->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table source geometry");
    auto& info = *static_cast<cugeo_geometry_cuda_geometry_info*>(geometry_info);
    auto& report = *static_cast<cugeo_geometry_cuda_cuda_wkb_decode_report*>(decode_report);
    if (info.struct_size != sizeof(cugeo_geometry_cuda_geometry_info) ||
        report.struct_size != sizeof(cugeo_geometry_cuda_cuda_wkb_decode_report))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table source geometry CugeoGeometryCuda records");
    auto* state = static_cast<NativeTableState*>(table->native_state());
    auto const* source = state ? state->source_metadata() : nullptr;
    if (source == nullptr || ordinal >= source->columns.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table source column");
    auto const* kept = state->source_geometry(ordinal);
    if (kept == nullptr || !state->fields()[ordinal].decoded) return;
    info = kept->info();
    output->has_decode_report = kept->report().has_value();
    output->present_family_mask = state->fields()[ordinal].null_count == table->metadata().row_count
        ? 0 : kept->info().family_mask;
    if (kept->report()) report = *kept->report();
    output->kind = kept->kind();
    output->flags = kept->flags();
    output->srid = kept->srid();
    cugeo_geometry_cuda_geometry_retain(kept->geometry());
    *geometry = kept->geometry();
  });
}

cugeo_geometry_cudf_status runtime_table_get_source_column_info(cugeo_geometry_cudf_table* table, std::uint64_t ordinal,
                                                  cugeo_geometry_cudf_parquet_column_info* output,
                                                  cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (table == nullptr || output == nullptr || table->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table source column info");
    auto* state = static_cast<NativeTableState*>(table->native_state());
    auto const* source = state ? state->source_metadata() : nullptr;
    if (source == nullptr || ordinal >= source->columns.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "table source column");
    write_source_column_info(source->columns[ordinal], ordinal, output);
  });
}

}
