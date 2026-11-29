// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geojson_source.hpp"

#include "api_boundary.hpp"
#include "cuda_exhaustion.hpp"
#include "cuda_failure.hpp"
#include "decode_rejections.hpp"
#include "geojson_properties.hpp"
#include "identity.hpp"
#include "kvikio_setup.hpp"
#include "logical_type_contract.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "parquet_column_view.hpp"
#include "process_identity.hpp"
#include "runtime_bridge.hpp"
#include "sha256.hpp"
#include "source_metadata.hpp"
#include "spatial_status.hpp"
#include "table_records.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cudf/column/column.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/json.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {

struct GeoJsonOpened final {
  std::string path;
  std::uint32_t format{};
  std::uint32_t document_flags{};
  std::uint64_t file_bytes{};
  std::uint64_t features{};
  // The whole document and each Feature's "geometry" {begin, end} span.
  rmm::device_buffer chars;
  rmm::device_buffer geometry_spans;
  // Id (when present) and property columns, in metadata order.
  std::unique_ptr<::cudf::table> values;
  // Id/property columns, then the geometry column.
  std::vector<SourceColumnMetadata> columns;
  // Why an OPAQUE column is opaque (empty otherwise), per column.
  std::vector<std::string> conflicts;
};

}

using cugeo::geometry::cudf::detail::GeoJsonOpened;
using cugeo::geometry::cudf::detail::SourceColumnMetadata;
using cugeo::geometry::cudf::detail::StatusError;

cugeo_geometry_cudf_geojson_source::cugeo_geometry_cudf_geojson_source(std::pmr::memory_resource* resource,
                                           cugeo_geometry_cudf_context* context,
                                           std::shared_ptr<GeoJsonOpened> opened)
    : RefCounted(resource), context_(context),
      creator_pid_(cugeo::geometry::cudf::detail::current_process_id()),
      opened_(std::move(opened)) {
  if (resource == nullptr || context_ == nullptr || opened_ == nullptr ||
      context_->creator_pid() != creator_pid_)
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "GeoJSON source context");
  context_->retain();
}

void cugeo_geometry_cudf_geojson_source::destroy() noexcept {
  auto* context = context_;
  cugeo::geometry::cudf::detail::destroy_object(this);
  context->release();
}

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::uint64_t kChunkBytes = std::uint64_t{64} << 20;
constexpr std::string_view kGeometryName = "geometry";
constexpr std::string_view kIdName = "id";

bool process_usable(cugeo_geometry_cudf_context const* context) noexcept {
  return context != nullptr && context->creator_pid() == current_process_id();
}

// The whole file on the device, read in bounded chunks (directly when the
// datasource prefers device reads, else through one pageable host chunk).
rmm::device_buffer stage_file(std::string const& path, bool host_staging,
                              ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  std::unique_ptr<::cudf::io::datasource> source;
  try {
    source = ::cudf::io::datasource::create(path);
  } catch (std::bad_alloc const&) {
    throw;
  } catch (...) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "open GeoJSON file " + path);
  }
  auto const size = static_cast<std::uint64_t>(source->size());
  rmm::device_buffer device{size, stream, resource};
  auto* destination = static_cast<std::uint8_t*>(device.data());
  std::vector<std::uint8_t> host;
  for (std::uint64_t done = 0; done < size;) {
    auto const count = std::min(kChunkBytes, size - done);
    std::size_t read = 0;
    try {
      if (!host_staging && source->is_device_read_preferred(static_cast<std::size_t>(count))) {
        require_cuda(cudaStreamSynchronize(stream.get()), "GeoJSON staging wait");
        read = source->device_read(done, count, destination + done, stream);
      } else {
        host.resize(static_cast<std::size_t>(count));
        read = source->host_read(done, count, host.data());
        if (read == count)
          require_cuda(cudaMemcpyAsync(destination + done, host.data(), count,
                                       cudaMemcpyHostToDevice, stream.get()),
                       "GeoJSON staging copy");
        // The pageable chunk is reused: the copy must have consumed it.
        require_cuda(cudaStreamSynchronize(stream.get()), "GeoJSON staging copy");
      }
    } catch (StatusError const&) {
      throw;
    } catch (std::bad_alloc const&) {
      throw;
    } catch (...) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "read GeoJSON file " + path);
    }
    if (read != count) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "short read of GeoJSON file " + path);
    done += count;
  }
  return device;
}

// A defect of the document is named by the report; any other failure is
// classified by map_geojson_frame_status.
cugeo_geometry_cudf_status frame_status(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_geojson_frame_report const& report) {
  if (report.status == CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS) return CUGEO_GEOMETRY_CUDF_SRID_MISMATCH;
  if (report.status != CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_OK) return CUGEO_GEOMETRY_CUDF_IO_ERROR;
  return map_geojson_frame_status(status);
}

struct Framed final {
  std::uint64_t features{};
  std::uint32_t flags{};
  rmm::device_buffer geometry;
  rmm::device_buffer properties;
  rmm::device_buffer ids;
};

// Size query, then the framing call with exact capacity (at least 1, so an
// empty document is still validated).
Framed frame_document(NativeContextState& native, std::uint8_t const* chars,
                      std::uint64_t bytes, std::uint32_t format, ::cuda::stream_ref stream,
                      rmm::device_async_resource_ref resource) {
  cugeo_geometry_cuda_cuda_geojson_frame_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geojson_frame_desc);
  desc.mode = format == CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE ? CUGEO_GEOMETRY_CUDA_GEOJSON_SEQUENCE
                                               : CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION;
  desc.chars = chars;
  desc.chars_bytes = bytes;
  desc.cuda_context = native.cuda_context();
  desc.producer_stream = native.execution_stream();
  desc.device_ordinal = native.device_ordinal();
  auto call = [&](cugeo_geometry_cuda_geojson_frame_report& report) {
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geojson_frame_report);
    auto const status = cugeo_geometry_cuda_geojson_frame_device(native.spatial_context(), &desc, &report,
                                                   &stats, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
      throw StatusError(frame_status(status, report), diagnostic.message[0] == '\0'
                                                           ? "CugeoGeometryCuda GeoJSON framing"
                                                           : diagnostic.message);
  };
  cugeo_geometry_cuda_geojson_frame_report report;
  call(report);  // the size query
  Framed out;
  auto const capacity = std::max<std::uint64_t>(report.features, 1);
  if (capacity > std::numeric_limits<std::uint64_t>::max() / 16)
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "GeoJSON Feature count");
  out.geometry = rmm::device_buffer{capacity * 16, stream, resource};
  out.properties = rmm::device_buffer{capacity * 16, stream, resource};
  out.ids = rmm::device_buffer{capacity * 16, stream, resource};
  desc.capacity = capacity;
  desc.geometry_spans = static_cast<std::uint64_t*>(out.geometry.data());
  desc.properties_spans = static_cast<std::uint64_t*>(out.properties.data());
  desc.id_spans = static_cast<std::uint64_t*>(out.ids.data());
  // The allocations above are stream-ordered on the producer stream the SDK
  // waits for.
  call(report);
  out.features = report.features;
  out.flags = report.flags;
  return out;
}

cugeo_geometry_cudf_digest256 type_digest(SourceColumnMetadata const& value) {
  if (auto const digest = canonical_value_type_digest(
          value.logical_type, value.decimal_precision, value.decimal_scale, value.time_unit,
          value.timestamp_adjusted_to_utc, value.nullable ? 1u : 0u))
    return *digest;
  // The opaque identity Parquet sources publish for a source type.
  auto const preimage =
      std::string{R"({"domain":"spatial-execution/value-type","value":{"data":)"} +
      R"({"kind":"Opaque","detail":{"namespace":"parquet","name":"source-type-)" +
      std::to_string(value.source_type) + R"(","version":1}})" + R"(,"nullable":)" +
      (value.nullable ? "true" : "false") + "}}";
  auto const digest = Sha256::hash(preimage);
  cugeo_geometry_cudf_digest256 result{};
  std::memcpy(result.bytes, digest.data(), digest.size());
  return result;
}

::cudf::io::json_reader_options reader_options(rmm::device_buffer const& lines) {
  auto const span = ::cudf::device_span<std::byte const>(
      static_cast<std::byte const*>(lines.data()), lines.size());
  return ::cudf::io::json_reader_options::builder(::cudf::io::source_info(span))
      .lines(true)
      .strict_validation(true)
      .recovery_mode(::cudf::io::json_recovery_mode_t::FAIL)
      .compression(::cudf::io::compression_type::NONE)
      .build();
}

::cudf::io::table_with_metadata read_lines(::cudf::io::json_reader_options const& options,
                                         ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref resource) {
  try {
    return ::cudf::io::read_json(options, stream, resource);
  } catch (std::bad_alloc const&) {
    throw;
  } catch (std::exception const& error) {
    if (cuda_out_of_memory(error)) throw;
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, std::string{"GeoJSON properties: "} + error.what());
  }
}

// The {"i", "p"} columns of one read and the property columns by name.
struct LineColumns final {
  ::cudf::column_view id;
  std::unordered_map<std::string, ::cudf::size_type> properties;  // child index of p
  ::cudf::column_view p;
};
LineColumns line_columns(::cudf::io::table_with_metadata const& read, std::uint64_t rows) {
  auto const& schema = read.metadata.schema_info;
  auto const view = read.tbl->view();
  if (schema.size() != 2 || schema[0].name != "i" || schema[1].name != "p" ||
      view.num_columns() != 2 || static_cast<std::uint64_t>(view.num_rows()) != rows ||
      view.column(1).type().id() != ::cudf::type_id::STRUCT ||
      static_cast<std::size_t>(view.column(1).num_children()) != schema[1].children.size())
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON properties schema");
  LineColumns out{view.column(0), {}, view.column(1)};
  for (std::size_t k = 0; k < schema[1].children.size(); ++k)
    if (!out.properties.emplace(schema[1].children[k].name, static_cast<::cudf::size_type>(k)).second)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON properties schema");
  return out;
}

::cudf::io::schema_element element(::cudf::type_id type) {
  ::cudf::io::schema_element result{};
  result.type = ::cudf::data_type{type};
  return result;
}
::cudf::io::schema_element string_element() { return element(::cudf::type_id::STRING); }

// The type a column's JSON token kinds decide, or OPAQUE with a reason.
struct Decided final {
  ::cudf::type_id type{::cudf::type_id::EMPTY};
  std::uint32_t source_type{CUGEO_GEOMETRY_CUDF_SOURCE_OTHER};
  std::uint32_t logical_type{CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE};
  std::string conflict;
};
Decided decide(std::uint32_t kinds, std::string const& name) {
  using namespace geojson;
  Decided out;
  auto opaque = [&](std::string reason) {
    out.type = ::cudf::type_id::STRING;  // read, never projected
    out.conflict = "GeoJSON property '" + name + "' " + reason;
    return out;
  };
  if (kinds == 0 || kinds == kString) {
    out.type = ::cudf::type_id::STRING;
    out.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_TEXT;
    out.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
  } else if (kinds == kInteger) {
    out.type = ::cudf::type_id::INT64;
    out.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT64;
    out.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
  } else if ((kinds & ~(kInteger | kFraction | kBigInteger)) == 0 && (kinds & kFraction)) {
    // Fractions with integers, those beyond int64 included: binary64,
    // exactly rounded from the tokens.
    out.type = ::cudf::type_id::FLOAT64;
    out.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64;
    out.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
  } else if (kinds == kBoolean) {
    out.type = ::cudf::type_id::BOOL8;
    out.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8;
    out.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
  } else if (kinds & kNested) {
    return opaque("holds an object or array");
  } else if (kinds & kBigInteger) {
    return opaque("holds an integer beyond int64");
  } else {
    return opaque("mixes JSON value types (a type conflict)");
  }
  return out;
}

// Exactly rounded FLOAT64 values of a raw-token STRING column (numbers are
// their source text there) through the cugeo-geometry-cuda decimal parser, the
// strtod-exact parser every SDK reader uses. Null when a present value rounds
// to +-infinity (a number beyond binary64). Any other rejection is internal:
// the token kinds admitted only JSON numbers, which the parser's grammar
// contains.
std::unique_ptr<::cudf::column> exact_float64(NativeContextState const& native,
                                            ::cudf::column_view view, ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref resource) {
  auto const rows = static_cast<std::uint64_t>(view.size());
  rmm::device_buffer values{rows * sizeof(double), stream, resource};
  auto mask = view.nullable() ? ::cudf::copy_bitmask(view, stream, resource)
                              : rmm::device_buffer{0, stream, resource};
  if (rows != 0) {
    auto const text = parquet_byte_span(view, false, stream);
    if (text.offsets == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON number column layout");
    cugeo_geometry_cuda_cuda_decimal_parse_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_parse_report);
    cugeo_geometry_cuda_cuda_decimal_column_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_column_desc);
    desc.flags = (text.offset_width == 8 ? std::uint32_t{CUGEO_GEOMETRY_CUDA_DECIMAL_OFFSETS_INT64} : 0u) |
                 std::uint32_t{CUGEO_GEOMETRY_CUDA_DECIMAL_ADMIT_REJECTED};
    desc.rows = rows;
    desc.chars = text.chars;
    desc.chars_bytes = text.chars_bytes;
    desc.offsets = text.offsets;
    desc.offsets_bytes = text.offsets_bytes;
    if (auto const validity = cugeo::geometry::cudf_interop::column_validity(view); validity.bits != nullptr) {
      desc.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
      desc.validity = validity.bits;
      desc.validity_bytes = validity.bytes;
      desc.validity_bit_offset = validity.bit_offset;
    }
    desc.values = static_cast<double*>(values.data());
    desc.values_bytes = rows * sizeof(double);
    desc.report = &report;
    desc.cuda_context = native.cuda_context();
    desc.producer_stream = native.execution_stream();
    desc.device_ordinal = native.device_ordinal();
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    auto const status =
        cugeo_geometry_cuda_decimal_parse_binary64_device(native.spatial_context(), &desc, nullptr, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
      throw StatusError(map_decode_status(status),
                        diagnostic.message[0] ? std::string{diagnostic.message}
                                              : std::string{"GeoJSON number parse"});
    if (report.failed_rows != 0) {
      // A JSON number token is always in the parser's grammar, so a rejected
      // row is NONFINITE; an INVALID_NUMBER first failure is internal.
      if (report.first_failure_status == CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_NONFINITE) return nullptr;
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "GeoJSON number token outside the decimal grammar at row " +
                            std::to_string(report.first_failure_row));
    }
  }
  return std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::FLOAT64}, view.size(),
                                        std::move(values), std::move(mask), view.null_count());
}

// Reads the id and property columns: names (an inferring read), raw tokens
// (every column as quoted strings) to decide each column's type, then:
// FLOAT64 columns parsed exactly from their raw tokens, OPAQUE columns kept
// as raw tokens (never projected), and one pruned typed read for the TEXT,
// INT64 and BOOLEAN columns, skipped when there are none.
void read_properties(NativeContextState const& native, GeoJsonOpened& opened,
                     Framed const& framed, ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref resource) {
  auto const lines = geojson::build_lines(static_cast<std::uint8_t const*>(opened.chars.data()),
                                          static_cast<std::uint64_t const*>(framed.ids.data()),
                                          static_cast<std::uint64_t const*>(framed.properties.data()),
                                          opened.features, stream, resource);
  auto options = reader_options(lines);
  std::vector<std::string> names;  // first-appearance order
  {
    // Names only: a value whose kind varies by row reads as a string here.
    options.enable_mixed_types_as_string(true);
    auto inferred = read_lines(options, stream, resource);
    (void)line_columns(inferred, opened.features);
    for (auto const& child : inferred.metadata.schema_info[1].children) names.push_back(child.name);
  }
  // Raw tokens: kinds[0] the id's, kinds[k + 1] property k's.
  {
    auto p = element(::cudf::type_id::STRUCT);
    for (auto const& name : names) p.child_types.emplace(name, string_element());
    std::map<std::string, ::cudf::io::schema_element> types;
    types.emplace("i", string_element());
    types.emplace("p", std::move(p));
    options.set_dtypes(std::move(types));
  }
  // Mixed kinds stay strings here too: without it libcudf rejects a property
  // that is an object in one Feature and an array in another ("a mix of
  // lists and structs"), which is only a type conflict (OPAQUE).
  options.enable_keep_quotes(true);
  auto raw = read_lines(options, stream, resource);
  std::vector<std::uint32_t> kinds;
  std::vector<::cudf::size_type> raw_index;  // property k's child of "p"
  {
    auto const columns = line_columns(raw, opened.features);
    if (columns.properties.size() != names.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON properties columns");
    kinds.push_back(geojson::token_kinds(columns.id, stream));
    // Children of a never-null struct: their own masks are the property nulls.
    for (auto const& name : names) {
      auto const found = columns.properties.find(name);
      if (found == columns.properties.end())
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON properties columns");
      raw_index.push_back(found->second);
      kinds.push_back(geojson::token_kinds(columns.p.child(found->second), stream));
    }
  }
  // Decided types; the id column exists only when some Feature has an id.
  bool const ids = kinds[0] != 0;
  std::vector<Decided> decided;
  decided.push_back(decide(kinds[0], std::string{kIdName}));
  for (std::size_t k = 0; k < names.size(); ++k) {
    if (names[k] == kGeometryName)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        "GeoJSON property 'geometry' collides with the geometry column");
    if (ids && names[k] == kIdName)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        "GeoJSON property 'id' collides with the Feature id column");
    decided.push_back(decide(kinds[k + 1], names[k]));
  }
  // Slot 0 is the id, slot k + 1 property k. The typed read covers exactly
  // the TEXT, INT64 and BOOLEAN slots.
  auto typed_read = [](Decided const& d) {
    return d.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT || d.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ||
           d.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
  };
  bool const typed_id = ids && typed_read(decided[0]);
  bool any_typed = typed_id;
  for (std::size_t k = 0; k < names.size(); ++k) any_typed = any_typed || typed_read(decided[k + 1]);
  std::vector<std::unique_ptr<::cudf::column>> slots(names.size() + 1);
  if (any_typed) {
    auto p = element(::cudf::type_id::STRUCT);
    for (std::size_t k = 0; k < names.size(); ++k)
      if (typed_read(decided[k + 1])) p.child_types.emplace(names[k], element(decided[k + 1].type));
    std::map<std::string, ::cudf::io::schema_element> types;
    if (typed_id) types.emplace("i", element(decided[0].type));
    types.emplace("p", std::move(p));
    options.set_dtypes(std::move(types));
    options.enable_prune_columns(true);
    options.enable_mixed_types_as_string(false);
    options.enable_keep_quotes(false);
    auto typed = read_lines(options, stream, resource);
    auto const& schema = typed.metadata.schema_info;
    auto released = typed.tbl->release();
    if (schema.size() != released.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON typed properties schema");
    for (std::size_t c = 0; c < schema.size(); ++c) {
      if (static_cast<std::uint64_t>(released[c]->size()) != opened.features)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON typed properties rows");
      if (schema[c].name == "i" && typed_id) {
        if (released[c]->type().id() != decided[0].type)
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON typed id column");
        slots[0] = std::move(released[c]);
      } else if (schema[c].name == "p" && released[c]->type().id() == ::cudf::type_id::STRUCT &&
                 schema[c].children.size() ==
                     static_cast<std::size_t>(released[c]->num_children())) {
        auto children = released[c]->release();
        for (std::size_t j = 0; j < schema[c].children.size(); ++j) {
          auto const at = std::find(names.begin(), names.end(), schema[c].children[j].name);
          auto const k = static_cast<std::size_t>(at - names.begin());
          if (at == names.end() || !typed_read(decided[k + 1]) || slots[k + 1] ||
              children.children[j]->type().id() != decided[k + 1].type)
            throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON typed property column");
          slots[k + 1] = std::move(children.children[j]);
        }
      } else {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON typed properties schema");
      }
    }
  }
  // FLOAT64 and OPAQUE slots come from the raw tokens.
  auto raw_columns = raw.tbl->release();
  auto raw_children = raw_columns[1]->release();
  auto from_raw = [&](std::size_t slot) -> std::unique_ptr<::cudf::column>& {
    return slot == 0 ? raw_columns[0] : raw_children.children[raw_index[slot - 1]];
  };
  std::vector<std::unique_ptr<::cudf::column>> values;
  auto publish = [&](std::size_t slot, std::string name) {
    Decided decision = decided[slot];
    auto column = std::move(slots[slot]);
    if (!column && decision.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64) {
      column = exact_float64(native, from_raw(slot)->view(), stream, resource);
      if (!column) {
        decision = Decided{};
        decision.conflict = "GeoJSON property '" + name + "' holds a number beyond binary64";
      }
    }
    if (!column) {
      if (typed_read(decision) && decision.conflict.empty())
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON typed column missing");
      column = std::move(from_raw(slot));  // OPAQUE: read, never projected
    }
    SourceColumnMetadata meta;
    meta.name = std::move(name);
    meta.nullable = true;
    meta.source_type = decision.source_type;
    meta.logical_type = decision.logical_type;
    meta.type_digest = type_digest(meta);
    opened.columns.push_back(std::move(meta));
    opened.conflicts.push_back(decision.conflict);
    values.push_back(std::move(column));
  };
  if (ids) publish(0, std::string{kIdName});
  for (std::size_t k = 0; k < names.size(); ++k) publish(k + 1, names[k]);
  opened.values = std::make_unique<::cudf::table>(std::move(values));
}

SourceColumnMetadata geometry_metadata() {
  SourceColumnMetadata value;
  value.name = std::string{kGeometryName};
  value.nullable = true;
  value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
  value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
  value.geometry = true;
  value.geometry_family_mask = 0;
  value.geometry_axes = (1u << CUGEO_GEOMETRY_CUDA_XY) | (1u << CUGEO_GEOMETRY_CUDA_XYZ);
  value.geometry_srid = 4326;
  value.geometry_encoding = "GeoJSON";
  value.geometry_crs_state = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER;
  value.geometry_crs_format = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON;
  value.geometry_crs = R"("OGC:CRS84")";
  value.type_digest = type_digest(value);
  return value;
}

std::string copy_text(cugeo_geometry_cudf_bytes value, char const* subject) {
  require_bytes(value, CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES, true, subject);
  return {reinterpret_cast<char const*>(value.data), static_cast<std::size_t>(value.size)};
}

TableTextIndex append_text(TablePreflight& result, std::string_view value) {
  auto const offset = result.text.size();
  result.text.insert(result.text.end(), value.begin(), value.end());
  return {offset, value.size()};
}

NativeDeviceAllocationEvidence evidence(void const* pointer, std::uint64_t bytes) noexcept {
  if (pointer == nullptr || bytes == 0) return {};
  auto const base = reinterpret_cast<std::uintptr_t>(pointer);
  return {base, bytes, base};
}

struct Projection final {
  std::string input_id;
  std::string row_domain_name;
  std::vector<std::size_t> columns;  // metadata ordinals, projection order
};

Projection validate_projection(GeoJsonOpened const& opened,
                               cugeo_geometry_cudf_parquet_projection const& descriptor) {
  require_header(descriptor, "GeoJSON projection");
  if (!reserved_zero(descriptor.reserved, std::size(descriptor.reserved)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "GeoJSON projection");
  if ((descriptor.column_count == 0) != (descriptor.columns == nullptr))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoJSON projected columns");
  if (descriptor.column_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "GeoJSON projected columns");
  Projection result;
  result.input_id = descriptor.input_id.size == 0 ? opened.path
                                                  : copy_text(descriptor.input_id, "GeoJSON input id");
  result.row_domain_name = descriptor.row_domain_name.size == 0
                               ? result.input_id
                               : copy_text(descriptor.row_domain_name, "GeoJSON row domain");
  std::unordered_map<std::string_view, std::size_t> by_name;
  for (std::size_t index = 0; index + 1 < opened.columns.size(); ++index)
    by_name.emplace(opened.columns[index].name, index);
  std::vector<bool> seen(opened.columns.size());
  for (std::uint64_t index = 0; index < descriptor.column_count; ++index) {
    auto const name = copy_text(descriptor.columns[index], "GeoJSON column name");
    if (name == kGeometryName)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "the GeoJSON geometry column has no byte representation; decode it "
                        "with cugeo_geometry_cudf_geojson_source_decode_geometry");
    auto const found = by_name.find(name);
    if (found == by_name.end())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "missing GeoJSON projected column");
    if (seen[found->second])
      throw StatusError(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "duplicate GeoJSON projected column");
    seen[found->second] = true;
    if (!opened.conflicts[found->second].empty())
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, opened.conflicts[found->second]);
    result.columns.push_back(found->second);
  }
  return result;
}

Unpublished<cugeo_geometry_cudf_table> projected_table(cugeo_geometry_cudf_context* context, NativeContextState& native,
                                         GeoJsonOpened const& opened, Projection const& projection,
                                         std::vector<std::unique_ptr<::cudf::column>> columns,
                                         std::uint64_t rows, ::cuda::stream_ref stream) {
  auto table = std::make_unique<::cudf::table>(std::move(columns));
  if (rows == 0 && table->num_columns() != 0)
    table = attach_empty_text_offsets(std::move(table), stream, native.input_resource());
  SourceTableMetadata selected;
  selected.path = opened.path;
  selected.paths = {opened.path};
  selected.source_row_count = rows;
  TablePreflight preflight{std::pmr::get_default_resource()};
  preflight.row_count = rows;
  preflight.input_id = append_text(preflight, projection.input_id);
  preflight.row_domain_name = append_text(preflight, projection.row_domain_name);
  preflight.table_version = next_identity();
  preflight.table_owner = next_identity();
  preflight.row_domain_version = next_identity();
  preflight.row_domain_owner = next_identity();
  std::vector<NativeOrdinaryField> fields;
  for (std::size_t index = 0; index < projection.columns.size(); ++index) {
    auto const& meta = opened.columns[projection.columns[index]];
    auto const view = table->view().column(static_cast<::cudf::size_type>(index));
    if (static_cast<std::uint64_t>(view.size()) != rows)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON column row count");
    selected.columns.push_back(meta);
    auto const field_id = static_cast<std::uint32_t>(index + 1);
    auto const mask_bytes =
        view.nullable()
            ? static_cast<std::uint64_t>(::cudf::bitmask_allocation_size_bytes(view.offset() + view.size()))
            : 0;
    NativeOrdinaryField field{field_id, meta.logical_type, meta.nullable,
                              static_cast<std::uint64_t>(view.null_count()), view};
    auto const bytes = parquet_byte_span(view, false, stream);
    if (bytes.offsets != nullptr) {
      field.text_offsets_allocation = evidence(bytes.offsets, bytes.offsets_bytes);
      field.text_chars_allocation = evidence(bytes.chars, bytes.chars_bytes);
    } else if (::cudf::is_fixed_width(view.type())) {
      field.values_allocation =
          evidence(view.head(), static_cast<std::uint64_t>(view.size()) * ::cudf::size_of(view.type()));
    }
    field.validity_allocation = evidence(view.null_mask(), mask_bytes);
    fields.push_back(field);

    ColumnPreflight record{};
    record.field_id = field_id;
    record.logical_type = meta.logical_type;
    record.decimal_precision = meta.decimal_precision;
    record.decimal_scale = meta.decimal_scale;
    record.time_unit = meta.time_unit;
    record.timestamp_adjusted_to_utc = meta.timestamp_adjusted_to_utc;
    record.type_digest = meta.type_digest;
    record.nullable = meta.nullable;
    record.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    record.layout = bytes.offsets != nullptr ? CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT : CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    record.field_name = append_text(preflight, meta.name);
    record.row_count = rows;
    record.column_version = next_identity();
    record.column_owner = preflight.table_owner;
    preflight.field_index.emplace(field_id, TableFieldIndexEntry{false, index});
    preflight.columns.push_back(record);
  }
  auto native_table = adopt_parquet_table(native, std::move(table), std::move(selected), std::move(fields));
  return Unpublished<cugeo_geometry_cudf_table>{
      copy_native_table(context, preflight, std::move(native_table))};
}

}

cugeo_geometry_cudf_status runtime_geojson_source_open(cugeo_geometry_cudf_context* context,
                                         cugeo_geometry_cudf_geojson_source_desc const* descriptor,
                                         cugeo_geometry_cudf_geojson_source** output,
                                         cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr || output == nullptr || !process_usable(context))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoJSON source open");
    if (descriptor == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null GeoJSON source descriptor");
    require_header(*descriptor, "GeoJSON source descriptor");
    if (!reserved_zero(descriptor->reserved, std::size(descriptor->reserved)))
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "GeoJSON source descriptor");
    if (descriptor->staging != CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_AUTO &&
        descriptor->staging != CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_HOST)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoJSON staging mode");
    if (descriptor->format != CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION &&
        descriptor->format != CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoJSON source format");
    auto opened = std::make_shared<GeoJsonOpened>();
    opened->path = copy_text(descriptor->path, "GeoJSON path");
    opened->format = descriptor->format;
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr || native->spatial_context() == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "GeoJSON source context");
    configure_kvikio_once(*native);
    auto scope = native->primary_scope();
    auto stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
    auto const resource = native->input_resource();
    opened->chars = stage_file(opened->path, descriptor->staging == CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_HOST,
                                stream, resource);
    opened->file_bytes = opened->chars.size();
    auto framed = frame_document(*native, static_cast<std::uint8_t const*>(opened->chars.data()),
                                 opened->file_bytes, opened->format, stream, resource);
    opened->features = framed.features;
    opened->document_flags = framed.flags;
    if (opened->features > static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()) ||
        opened->features > native->maximum_rows())
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "GeoJSON Feature count exceeds the per-table row limit");
    if (opened->features != 0) {
      read_properties(*native, *opened, framed, stream, resource);
    } else {
      opened->values = std::make_unique<::cudf::table>(std::vector<std::unique_ptr<::cudf::column>>{});
    }
    opened->geometry_spans = std::move(framed.geometry);
    opened->columns.push_back(geometry_metadata());
    opened->conflicts.emplace_back();
    require_cuda(cudaStreamSynchronize(stream.get()), "GeoJSON source open");
    scope.finish();
    *output = allocate_object<cugeo_geometry_cudf_geojson_source>(context->memory_resource(), context, std::move(opened));
  });
}

void runtime_geojson_source_retain(cugeo_geometry_cudf_geojson_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->retain();
}
void runtime_geojson_source_release(cugeo_geometry_cudf_geojson_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->release();
}

cugeo_geometry_cudf_status runtime_geojson_source_get_info(cugeo_geometry_cudf_geojson_source* source,
                                             cugeo_geometry_cudf_geojson_source_info* output,
                                             cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoJSON source info");
    auto const& opened = source->opened();
    output->feature_count = opened.features;
    output->column_count = opened.columns.size();
    output->file_bytes = opened.file_bytes;
    output->format = opened.format;
    output->document_flags = opened.document_flags;
    output->path = borrowed_bytes(opened.path);
  });
}

cugeo_geometry_cudf_status runtime_geojson_source_get_column_info(cugeo_geometry_cudf_geojson_source* source,
                                                    std::uint64_t ordinal,
                                                    cugeo_geometry_cudf_parquet_column_info* output,
                                                    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id() ||
        ordinal >= source->opened().columns.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoJSON source column");
    auto const& column = source->opened().columns[ordinal];
    output->ordinal = ordinal;
    output->source_type = column.source_type;
    output->logical_type = column.logical_type;
    output->nullable = static_cast<std::uint32_t>(column.nullable);
    output->is_geometry = static_cast<std::uint32_t>(column.geometry);
    output->geometry_family_mask = column.geometry_family_mask;
    output->geometry_axes = column.geometry_axes;
    output->geometry_srid = column.geometry_srid;
    output->decimal_precision = column.decimal_precision;
    output->decimal_scale = column.decimal_scale;
    output->time_unit = column.time_unit;
    output->timestamp_adjusted_to_utc = column.timestamp_adjusted_to_utc;
    output->type_digest = column.type_digest;
    output->name = borrowed_bytes(column.name);
    output->geometry_encoding = borrowed_bytes(column.geometry_encoding);
    output->geometry_crs = borrowed_bytes(column.geometry_crs);
    output->geometry_crs_format = column.geometry_crs_format;
    output->primary_geometry = column.primary_geometry ? 1u : 0u;
    output->geometry_record_labels = 0;
    output->geometry_crs_state = column.geometry_crs_state;
    output->bbox_prunable = 0;
  });
}

cugeo_geometry_cudf_status runtime_geojson_source_read(cugeo_geometry_cudf_geojson_source* source,
                                         cugeo_geometry_cudf_parquet_projection const* descriptor,
                                         cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !descriptor || !output || source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoJSON source read");
    source->retain();
    struct Release final {
      cugeo_geometry_cudf_geojson_source* value;
      ~Release() { value->release(); }
    } release{source};
    auto const& opened = source->opened();
    auto const projection = validate_projection(opened, *descriptor);
    auto* context = source->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "GeoJSON context");
    auto scope = native->primary_scope();
    auto stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
    std::vector<std::unique_ptr<::cudf::column>> columns;
    for (auto const ordinal : projection.columns)
      columns.push_back(std::make_unique<::cudf::column>(
          opened.values->view().column(static_cast<::cudf::size_type>(ordinal)), stream,
          native->input_resource()));
    auto table = projected_table(context, *native, opened, projection, std::move(columns),
                                 opened.features, stream);
    scope.finish();
    table.publish(output);
  });
}

cugeo_geometry_cudf_status runtime_geojson_source_decode_geometry(cugeo_geometry_cudf_geojson_source* source, std::uint32_t kind,
                                                    void const* identity,
                                                    cugeo_geometry_cudf_decode_options options,
                                                    cugeo_geometry_cudf_decode_rejections* rejections,
                                                    void** geometry,
                                                    void* geometry_info,
                                                    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !identity || !geometry || !geometry_info ||
        source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoJSON geometry decode");
    auto const admit = admit_rejected(options, rejections, "GeoJSON geometry decode");
    source->retain();
    struct Release final {
      cugeo_geometry_cudf_geojson_source* value;
      ~Release() { value->release(); }
    } release{source};
    auto const& opened = source->opened();
    auto* context = source->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr || native->spatial_context() == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "GeoJSON geometry context");
    cugeo_geometry_cuda_cuda_geojson_column_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geojson_column_desc);
    std::memcpy(&desc.identity, identity, sizeof(desc.identity));
    auto scope = native->primary_scope();
    auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
    std::unique_ptr<rmm::device_buffer> statuses;
    desc.kind = kind;
    desc.flags = CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_SPANS;
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    desc.rows = opened.features;
    desc.chars = static_cast<std::uint8_t const*>(opened.chars.data());
    desc.chars_bytes = opened.file_bytes;
    desc.offsets = opened.features ? opened.geometry_spans.data() : nullptr;
    desc.offsets_bytes = opened.features * 16;
    desc.cuda_context = native->cuda_context();
    desc.producer_stream = native->execution_stream();
    desc.device_ordinal = native->device_ordinal();
    auto* info = static_cast<cugeo_geometry_cuda_geometry_info*>(geometry_info);
    cugeo_geometry_cuda_geometry* decoded{};
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    cugeo_geometry_cuda_diagnostic spatial_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    auto status = cugeo_geometry_cuda_geometry_decode_geojson_device(native->spatial_context(), &desc, &decoded, &stats,
                                                       &spatial_diagnostic);
    PendingRejections pending;
    auto const admitted = admit && opened.features != 0 && status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    auto const rejected_diagnostic = spatial_diagnostic;
    if (admitted) {
      statuses = std::make_unique<rmm::device_buffer>(opened.features, stream,
                                                      native->input_resource());
      desc.row_status = static_cast<cugeo_geometry_cuda_geojson_row_status*>(statuses->data());
      desc.row_status_bytes = opened.features;
      desc.flags |= CUGEO_GEOMETRY_CUDA_GEOJSON_INVALID_AS_NULL;
      stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
      spatial_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
      status = cugeo_geometry_cuda_geometry_decode_geojson_device(native->spatial_context(), &desc, &decoded,
                                                     &stats, &spatial_diagnostic);
    }
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || decoded == nullptr) {
      throw StatusError(map_geometry_decode_status(status, desc.identity.srid),
                        spatial_diagnostic.message[0] == '\0' ? "CugeoGeometryCuda GeoJSON decode"
                                                              : spatial_diagnostic.message);
    }
    Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> unpublished{decoded};
    if (admitted) {
      constexpr auto refusals = (std::uint64_t{1} << CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS) |
                                (std::uint64_t{1} << CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_GEOMETRY_COLLECTION) |
                                (std::uint64_t{1} << CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_UNSUPPORTED_FAMILY);
      auto const flagged = complete_rejected_rows(enqueue_rejected_rows(*native, *statuses, opened.features,
                                               CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED, false, refusals, stream).get(), stream);
      if (flagged.refusal_status != 0) {
        auto const failure = flagged.refusal_status == CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS
                                 ? CUGEO_GEOMETRY_CUDA_CRS_MISMATCH : CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
        throw StatusError(map_geometry_decode_status(failure, desc.identity.srid),
                          "GeoJSON Feature " + std::to_string(flagged.refusal_row + 1) +
                              ": rejected geometry family or CRS");
      }
      if (flagged.rows == 0)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoJSON decode rejected no row");
      pending.hold(*context, std::move(statuses), opened.features, flagged,
                   map_geometry_decode_status(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, desc.identity.srid),
                   rejected_diagnostic.message);
    }
    spatial_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    status = cugeo_geometry_cuda_geometry_get_info(native->spatial_context(), decoded, info, &spatial_diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, spatial_diagnostic.message[0] == '\0'
                                                    ? "CugeoGeometryCuda GeoJSON geometry info"
                                                    : spatial_diagnostic.message);
    }
    scope.finish();
    if (admit) pending.publish(*rejections);
    unpublished.publish(geometry);
  });
}

}
