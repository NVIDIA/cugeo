// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "source_geometry_decode.hpp"
#include "csv_source.hpp"

#include "api_boundary.hpp"
#include "cuda_exhaustion.hpp"
#include "cuda_failure.hpp"
#include "decode_rejections.hpp"
#include "geoarrow_ingest.hpp"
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
#include "wkb_record_errors.hpp"

#include <cugeo/geometry/cudf_interop/interop/bytes.hpp>
#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cugeo/geometry/cudf/memory_coordinator.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/csv.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/convert/convert_integers.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/strip.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {

enum class CsvValueType : std::uint8_t { text, int64, float64 };

struct CsvOpened final {
  NativeContextState* native{};
  std::string path;
  std::uint64_t file_bytes{};
  std::uint32_t mode{};
  std::int32_t srid{};
  // Resident columns, one of the two per CSV column. A TEXT column keeps the
  // strings libcudf read (row 0 is the header, rows 1.. the data); an INT64
  // or FLOAT64 column is converted once at open, keeps only its typed data
  // rows, and its text is freed. `data` views every column's data rows.
  std::vector<std::unique_ptr<::cudf::column>> text;
  std::vector<std::unique_ptr<::cudf::column>> typed;
  std::unique_ptr<persistent_input_reservation> reservation;
  std::vector<::cudf::column_view> data;
  std::uint64_t rows{};
  std::vector<CsvValueType> types;
  // CSV columns in file order, then the geometry column unless NONE.
  std::vector<SourceColumnMetadata> columns;
  // Declared roles as CSV column ordinals.
  std::size_t geometry_column{};
  std::size_t ordinates[3]{};
  std::size_t ordinate_count{};

  CsvOpened() = default;
  CsvOpened(CsvOpened const&) = delete;
  CsvOpened& operator=(CsvOpened const&) = delete;
  ~CsvOpened() {
    data.clear();
    auto const owns = [](auto const& columns) {
      return std::any_of(columns.begin(), columns.end(),
                         [](auto const& column) { return column != nullptr; });
    };
    if (!owns(text) && !owns(typed)) return;
    try {
      auto scope = native->primary_scope();
      require_cuda(
          cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(native->execution_stream())),
          "CSV source retirement");
      text.clear();
      typed.clear();
      reservation.reset();
      scope.finish();
    } catch (...) {
      // Without the primary context (or with unretired stream work) the
      // allocations cannot be freed safely: keep them and their admission.
      native->quarantine_pending_work();
      for (auto& column : text) (void)column.release();
      for (auto& column : typed) (void)column.release();
      (void)reservation.release();
    }
  }
};

}

using cugeo::geometry::cudf::detail::CsvOpened;
using cugeo::geometry::cudf::detail::CsvValueType;
using cugeo::geometry::cudf::detail::SourceColumnMetadata;
using cugeo::geometry::cudf::detail::StatusError;

cugeo_geometry_cudf_csv_source::cugeo_geometry_cudf_csv_source(std::pmr::memory_resource* resource,
                                   cugeo_geometry_cudf_context* context,
                                   std::unique_ptr<CsvOpened> opened)
    : RefCounted(resource), context_(context),
      creator_pid_(cugeo::geometry::cudf::detail::current_process_id()),
      opened_(std::move(opened)) {
  if (resource == nullptr || context_ == nullptr || opened_ == nullptr ||
      context_->creator_pid() != creator_pid_)
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "CSV source context");
  context_->retain();
}

cugeo_geometry_cudf_csv_source::~cugeo_geometry_cudf_csv_source() = default;

void cugeo_geometry_cudf_csv_source::destroy() noexcept {
  auto* context = context_;
  cugeo::geometry::cudf::detail::destroy_object(this);
  context->release();
}

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::string_view kDefaultGeometryName = "geometry";
constexpr std::int32_t kMaximumSrid = 999999;

bool process_usable(cugeo_geometry_cudf_context const* context) noexcept {
  return context != nullptr && context->creator_pid() == current_process_id();
}

::cuda::stream_ref stream_of(NativeContextState const& native) {
  return ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native.execution_stream())};
}

void download(void* destination, void const* source, std::size_t bytes,
              ::cuda::stream_ref stream) {
  if (bytes == 0) return;
  require_cuda(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToHost,
                               stream.get()),
               "CSV device download");
  require_cuda(cudaStreamSynchronize(stream.get()), "CSV device download");
}

std::string copy_text(cugeo_geometry_cudf_bytes value, char const* subject, bool required = false) {
  require_bytes(value, CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES, required, subject);
  return {reinterpret_cast<char const*>(value.data),
          static_cast<std::size_t>(value.size)};
}

cugeo_geometry_cudf_digest256 type_digest(SourceColumnMetadata const& value) {
  if (auto const digest = canonical_value_type_digest(
          value.logical_type, value.decimal_precision, value.decimal_scale,
          value.time_unit, value.timestamp_adjusted_to_utc,
          value.nullable ? 1u : 0u))
    return *digest;
  auto const preimage =
      std::string{R"({"domain":"spatial-execution/value-type","value":{"data":)"} +
      R"({"kind":"Opaque","detail":{"namespace":"parquet","name":"source-type-)" +
      std::to_string(value.source_type) + R"(","version":1}})" +
      R"(,"nullable":)" + (value.nullable ? "true" : "false") + "}}";
  auto const digest = Sha256::hash(preimage);
  cugeo_geometry_cudf_digest256 result{};
  std::memcpy(result.bytes, digest.data(), digest.size());
  return result;
}

// Borrowed device layout of one strings column for the cugeo-geometry-cuda text
// descriptors: offsets address chars; validity is Arrow LSB-first with the
// view's offset as bit offset.
struct TextColumn final {
  cugeo::geometry::cudf_interop::byte_span bytes;
  cugeo::geometry::cudf_interop::validity_bitmap validity;
};

TextColumn text_column(::cudf::column_view view, ::cuda::stream_ref stream) {
  TextColumn result;
  result.bytes = parquet_byte_span(view, false, stream);
  if (result.bytes.offsets == nullptr)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "CSV text column layout");
  result.validity = cugeo::geometry::cudf_interop::column_validity(view);
  return result;
}

std::string spatial_message(cugeo_geometry_cuda_diagnostic const& diagnostic,
                            char const* fallback) {
  return diagnostic.message[0] == '\0' ? std::string{fallback}
                                       : std::string{diagnostic.message};
}

struct DecimalParse final {
  cugeo_geometry_cuda_status status{CUGEO_GEOMETRY_CUDA_SUCCESS};
  cugeo_geometry_cudf_status mapped{CUGEO_GEOMETRY_CUDF_SUCCESS};
  std::string message;
  cugeo_geometry_cuda_cuda_decimal_parse_report report{};
};

// One call of the exactly rounded cugeo-geometry-cuda parser over a text column.
// values/row_status are optional device outputs of rows entries.
DecimalParse parse_decimal(NativeContextState const& native, ::cudf::column_view view,
                           double* values, std::uint8_t* row_status, bool admit,
                           ::cuda::stream_ref stream) {
  DecimalParse result;
  result.report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_parse_report);
  auto const rows = static_cast<std::uint64_t>(view.size());
  if (rows == 0) {
    result.report.row_statuses_final = 1;
    return result;
  }
  auto const text = text_column(view, stream);
  cugeo_geometry_cuda_cuda_decimal_column_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_decimal_column_desc);
  desc.flags = (text.bytes.offset_width == 8 ? std::uint32_t{CUGEO_GEOMETRY_CUDA_DECIMAL_OFFSETS_INT64} : 0u) |
               (admit ? std::uint32_t{CUGEO_GEOMETRY_CUDA_DECIMAL_ADMIT_REJECTED} : 0u);
  desc.rows = rows;
  desc.chars = text.bytes.chars;
  desc.chars_bytes = text.bytes.chars_bytes;
  desc.offsets = text.bytes.offsets;
  desc.offsets_bytes = text.bytes.offsets_bytes;
  if (text.validity.bits != nullptr) {
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
    desc.validity = text.validity.bits;
    desc.validity_bytes = text.validity.bytes;
    desc.validity_bit_offset = text.validity.bit_offset;
  }
  if (values != nullptr) {
    desc.values = values;
    desc.values_bytes = rows * sizeof(double);
  }
  if (row_status != nullptr) {
    desc.row_status = row_status;
    desc.row_status_bytes = rows;
  }
  desc.report = &result.report;
  desc.cuda_context = native.cuda_context();
  desc.producer_stream = native.execution_stream();
  desc.device_ordinal = native.device_ordinal();
  cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  result.status = cugeo_geometry_cuda_decimal_parse_binary64_device(native.spatial_context(),
                                                      &desc, &stats, &diagnostic);
  if (result.status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    result.mapped = map_decode_status(result.status);
    result.message = spatial_message(diagnostic, "CugeoGeometryCuda decimal parse");
  }
  return result;
}

bool all_true(::cudf::column_view flags, ::cuda::stream_ref stream,
              rmm::device_async_resource_ref resource) {
  auto const result = ::cudf::reduce(
      flags, *::cudf::make_all_aggregation<::cudf::reduce_aggregation>(),
      ::cudf::data_type{::cudf::type_id::BOOL8}, stream, resource);
  if (!result->is_valid(stream)) return false;
  return static_cast<::cudf::numeric_scalar<bool> const&>(*result).value(stream);
}

bool any_true(::cudf::column_view flags, ::cuda::stream_ref stream,
              rmm::device_async_resource_ref resource) {
  auto const result = ::cudf::reduce(
      flags, *::cudf::make_any_aggregation<::cudf::reduce_aggregation>(),
      ::cudf::data_type{::cudf::type_id::BOOL8}, stream, resource);
  if (!result->is_valid(stream)) return false;
  return static_cast<::cudf::numeric_scalar<bool> const&>(*result).value(stream);
}

// PostgreSQL's isspace(), which both int8 and float8 input trim; the
// cugeo-geometry-cuda decimal parser trims the same set.
constexpr char kTrimmed[] = " \t\n\v\f\r";

std::unique_ptr<::cudf::column> trimmed(::cudf::column_view view, ::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref resource) {
  return ::cudf::strings::strip(::cudf::strings_column_view{view}, ::cudf::strings::side_type::BOTH,
                              ::cudf::string_scalar{kTrimmed, true, stream, resource}, stream,
                              resource);
}

// A FLOAT64 column of the view's rows when every present row is a decimal
// number the exact parser accepts as finite, else null (the column is TEXT).
std::unique_ptr<::cudf::column> decimal_column(NativeContextState const& native,
                                             ::cudf::column_view view, ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref resource) {
  auto const rows = static_cast<std::uint64_t>(view.size());
  rmm::device_buffer values{rows * sizeof(double), stream, resource};
  auto const parsed =
      parse_decimal(native, view, static_cast<double*>(values.data()), nullptr, true, stream);
  if (parsed.status != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw StatusError(parsed.mapped, parsed.message);
  if (parsed.report.failed_rows != 0) return nullptr;
  auto mask = view.nullable() ? ::cudf::copy_bitmask(view, stream, resource)
                              : rmm::device_buffer{0, stream, resource};
  return std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::FLOAT64}, view.size(),
                                        std::move(values), std::move(mask), view.null_count());
}

// Converts an attribute column once, deciding its type from the whole column
// (see cugeo_geometry_cudf_csv_source_open): the INT64 or FLOAT64 column, or null for TEXT.
std::unique_ptr<::cudf::column> infer_column(NativeContextState const& native,
                                           ::cudf::column_view view, CsvValueType& type,
                                           ::cuda::stream_ref stream,
                                           rmm::device_async_resource_ref resource) {
  type = CsvValueType::text;
  if (view.size() == 0 || view.null_count() == view.size()) return nullptr;
  auto const values = trimmed(view, stream, resource);
  ::cudf::strings_column_view const strings{values->view()};
  // A leading zero before another digit ("007", "-01", "00.5") keeps the
  // text: such values are codes, not numbers.
  auto const leading_zero = ::cudf::strings::regex_program::create("^[+-]?0[0-9]");
  if (any_true(::cudf::strings::matches_re(strings, *leading_zero, stream, resource)->view(),
               stream, resource))
    return nullptr;
  auto const integers = ::cudf::strings::is_integer(strings, stream, resource);
  auto const ranged = ::cudf::strings::is_integer(strings, ::cudf::data_type{::cudf::type_id::INT64},
                                                stream, resource);
  // An integer beyond int64 keeps the text rather than rounding into FLOAT64.
  if (!all_true(::cudf::binary_operation(integers->view(), ranged->view(),
                                       ::cudf::binary_operator::EQUAL,
                                       ::cudf::data_type{::cudf::type_id::BOOL8}, stream, resource)
                    ->view(),
                stream, resource))
    return nullptr;
  if (all_true(integers->view(), stream, resource)) {
    type = CsvValueType::int64;
    return ::cudf::strings::to_integers(strings, ::cudf::data_type{::cudf::type_id::INT64}, stream,
                                      resource);
  }
  auto result = decimal_column(native, view, stream, resource);
  if (result) type = CsvValueType::float64;
  return result;
}

SourceColumnMetadata attribute_metadata(std::string name, CsvValueType type) {
  SourceColumnMetadata value;
  value.name = std::move(name);
  value.nullable = true;
  switch (type) {
    case CsvValueType::int64:
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT64;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
      break;
    case CsvValueType::float64:
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
      break;
    case CsvValueType::text:
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_TEXT;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
      break;
  }
  value.type_digest = type_digest(value);
  return value;
}

SourceColumnMetadata geometry_metadata(std::string name, std::uint32_t mode,
                                       std::int32_t srid, bool z) {
  SourceColumnMetadata value;
  value.name = std::move(name);
  value.nullable = true;
  value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
  value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
  value.geometry = true;
  if (mode == CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY) {
    value.geometry_family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
    value.geometry_axes = z ? CUGEO_GEOMETRY_CUDF_AXES_XYZ : CUGEO_GEOMETRY_CUDF_AXES_XY;
  }
  value.geometry_srid = srid;
  value.geometry_encoding = "CSV";
  if (srid > 0) {
    value.geometry_crs_state = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER;
    value.geometry_crs_format = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_POSTGIS_SRID;
    resolve_source_srid(value);
  }
  value.type_digest = type_digest(value);
  return value;
}

// The header row (row 0 of every column) copied to the host.
std::vector<std::string> header_names(::cudf::table_view table,
                                      ::cuda::stream_ref stream) {
  std::vector<std::string> names;
  for (::cudf::size_type index = 0; index < table.num_columns(); ++index) {
    auto const row = ::cudf::slice(table.column(index), {0, 1})[0];
    auto const text = text_column(row, stream);
    if (row.nullable()) {
      std::uint8_t byte{};
      download(&byte, text.validity.bits + text.validity.bit_offset / 8, 1, stream);
      if ((byte >> (text.validity.bit_offset % 8) & 1u) == 0)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                          "CSV header column " + std::to_string(index) + " is empty");
    }
    std::int64_t offsets[2]{};
    if (text.bytes.offset_width == 8) {
      download(offsets, text.bytes.offsets, 16, stream);
    } else {
      std::int32_t narrow[2]{};
      download(narrow, text.bytes.offsets, 8, stream);
      offsets[0] = narrow[0];
      offsets[1] = narrow[1];
    }
    if (offsets[0] < 0 || offsets[1] < offsets[0] ||
        static_cast<std::uint64_t>(offsets[1]) > text.bytes.chars_bytes ||
        offsets[1] - offsets[0] > static_cast<std::int64_t>(CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV header name length");
    std::string name(static_cast<std::size_t>(offsets[1] - offsets[0]), '\0');
    download(name.data(), text.bytes.chars + offsets[0], name.size(), stream);
    if (name.empty() ||
        !valid_utf8(reinterpret_cast<std::uint8_t const*>(name.data()), name.size()))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "CSV header column " + std::to_string(index) +
                            " is empty or not UTF-8");
    names.push_back(std::move(name));
  }
  return names;
}

struct Declared final {
  std::string path;
  std::uint32_t mode{};
  std::int32_t srid{};
  std::string geometry_column;
  std::string ordinates[3];
  std::string geometry_name;
  char delimiter{','};
  char quote{'"'};
};

Declared validate_descriptor(cugeo_geometry_cudf_csv_source_desc const& descriptor) {
  require_header(descriptor, "CSV source descriptor");
  if (descriptor.reserved0 != 0 || descriptor.reserved1 != 0 ||
      !reserved_zero(descriptor.reserved, std::size(descriptor.reserved)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "CSV source descriptor");
  Declared result;
  result.path = copy_text(descriptor.path, "CSV path", true);
  result.mode = descriptor.geometry_mode;
  result.srid = descriptor.srid;
  result.geometry_column = copy_text(descriptor.geometry_column, "CSV geometry column");
  result.ordinates[0] = copy_text(descriptor.x_column, "CSV x column");
  result.ordinates[1] = copy_text(descriptor.y_column, "CSV y column");
  result.ordinates[2] = copy_text(descriptor.z_column, "CSV z column");
  result.geometry_name = copy_text(descriptor.geometry_name, "CSV geometry name");
  auto const byte = [](std::uint8_t value, char fallback, char const* subject) {
    if (value == 0) return fallback;
    if (value != '\t' && (value > 0x7e || value < 0x20 || value == ' '))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, subject);
    return static_cast<char>(value);
  };
  result.delimiter = byte(descriptor.delimiter, ',', "CSV delimiter");
  result.quote = byte(descriptor.quote, '"', "CSV quote character");
  if (result.delimiter == result.quote)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV delimiter equals the quote character");
  auto const none = [&] {
    return result.ordinates[0].empty() && result.ordinates[1].empty() &&
           result.ordinates[2].empty();
  };
  switch (result.mode) {
    case CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_NONE:
      if (!result.geometry_column.empty() || !none() ||
          !result.geometry_name.empty() || result.srid != 0)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                          "a CSV source without geometry declares geometry roles");
      break;
    case CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY:
      if (!result.geometry_column.empty() || result.ordinates[0].empty() ||
          result.ordinates[1].empty())
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                          "CSV POINT_XY declares x_column and y_column only");
      break;
    case CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT:
    case CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB:
      if (result.geometry_column.empty() || !none())
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                          "CSV WKT/HEX_WKB declares geometry_column only");
      break;
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV geometry mode");
  }
  if (result.srid < 0 || result.srid > kMaximumSrid)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV SRID");
  if (result.mode != CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_NONE && result.geometry_name.empty())
    result.geometry_name = std::string{kDefaultGeometryName};
  return result;
}

// The file's bytes in a transient device buffer: the structure scan and
// libcudf's reader both read them, so the file is read from disk once.
rmm::device_buffer read_bytes(NativeContextState const& native, Declared const& declared,
                              std::uint64_t bytes, ::cuda::stream_ref stream) {
  std::ifstream file{declared.path, std::ios::binary};
  std::vector<char> host(static_cast<std::size_t>(bytes));
  if (!file || !file.read(host.data(), static_cast<std::streamsize>(bytes)) ||
      file.peek() != std::ifstream::traits_type::eof())
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "read CSV " + declared.path);
  rmm::device_buffer device{static_cast<std::size_t>(bytes), stream, native.input_resource()};
  require_cuda(cudaMemcpyAsync(device.data(), host.data(), host.size(), cudaMemcpyHostToDevice,
                               stream.get()),
               "CSV upload");
  require_cuda(cudaStreamSynchronize(stream.get()), "CSV upload");
  return device;
}

std::string structure_row(std::uint64_t record) {
  return record == 0 ? std::string{"the header record"}
                     : "data row " + std::to_string(record - 1);
}

// Row structure fails closed: libcudf would silently NULL-fill short
// records, drop the fields of long ones, close an unterminated quote at the
// end of the file and drop a record that starts with a carriage return.
void check_structure(NativeContextState const& native, Declared const& declared,
                     rmm::device_buffer const& bytes, ::cuda::stream_ref stream) {
  cugeo_geometry_cuda_cuda_csv_structure_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_csv_structure_report);
  cugeo_geometry_cuda_cuda_csv_structure_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_csv_structure_desc);
  desc.delimiter = static_cast<std::uint8_t>(declared.delimiter);
  desc.quote = static_cast<std::uint8_t>(declared.quote);
  desc.chars = static_cast<std::uint8_t const*>(bytes.data());
  desc.chars_bytes = bytes.size();
  desc.report = &report;
  desc.cuda_context = native.cuda_context();
  desc.producer_stream = reinterpret_cast<CUstream>(stream.get());
  desc.device_ordinal = native.device_ordinal();
  cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  auto const status =
      cugeo_geometry_cuda_csv_structure_device(native.spatial_context(), &desc, &stats, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw StatusError(map_decode_status(status),
                      spatial_message(diagnostic, "CugeoGeometryCuda CSV structure scan"));
  auto const at = " (byte " + std::to_string(report.first_bad_byte) + ")";
  auto const row = structure_row(report.first_bad_record);
  switch (report.status) {
    case CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_OK: return;
    case CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_FIELD_COUNT:
      throw StatusError(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT,
                        "CSV " + declared.path + ": " + row + at + " has " +
                            std::to_string(report.first_bad_fields) + " fields but the header has " +
                            std::to_string(report.fields) + " (" +
                            std::to_string(report.bad_records) + " records differ)");
    case CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_UNTERMINATED_QUOTE:
      throw StatusError(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, "CSV " + declared.path + ": the quoted field opened in " +
                                                 row + at + " is not closed at the end of the file");
    case CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_MALFORMED_QUOTE:
      throw StatusError(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT,
                        "CSV " + declared.path + ": malformed quoting in " + row + at +
                            " (text after a closing quote, or a doubled quote right after a "
                            "line break inside a quoted field)");
    case CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_CARRIAGE_RETURN:
      throw StatusError(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, "CSV " + declared.path + ": " + row + at +
                                                 " starts with a carriage return that is not a "
                                                 "line end");
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "CSV structure verdict");
  }
}

std::unique_ptr<::cudf::table> read_file(NativeContextState const& native,
                                       Declared const& declared,
                                       rmm::device_buffer const& bytes,
                                       ::cuda::stream_ref stream) {
  // header(-1): the header row is read as data, so its names reach us
  // verbatim (libcudf would rename empty and duplicate names). Every column is
  // text; only an empty field (quoted or not) is NULL.
  auto const span = ::cudf::device_span<std::byte const>{
      static_cast<std::byte const*>(bytes.data()), bytes.size()};
  auto options =
      ::cudf::io::csv_reader_options::builder(::cudf::io::source_info{span})
          .compression(::cudf::io::compression_type::NONE)
          .header(-1)
          .delimiter(declared.delimiter)
          .quotechar(declared.quote)
          .quoting(::cudf::io::quote_style::MINIMAL)
          .doublequote(true)
          .skip_blank_lines(true)
          .dtypes(std::vector<::cudf::data_type>{::cudf::data_type{::cudf::type_id::STRING}})
          .keep_default_na(false)
          .na_values({""})
          .na_filter(true)
          .build();
  try {
    return std::move(::cudf::io::read_csv(options, stream, native.input_resource()).tbl);
  } catch (std::bad_alloc const&) {
    throw;
  } catch (StatusError const&) {
    throw;
  } catch (std::exception const& error) {
    if (cuda_out_of_memory(error)) throw;
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                      std::string{"read CSV "} + declared.path + ": " + error.what());
  }
}

std::size_t find_column(std::unordered_map<std::string_view, std::size_t> const& names,
                        std::string const& name, char const* role) {
  auto const found = names.find(name);
  if (found == names.end())
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      std::string{"CSV "} + role + " column '" + name + "' is missing");
  return found->second;
}

std::unique_ptr<CsvOpened> inspect(NativeContextState& native, Declared const& declared) {
  auto opened = std::make_unique<CsvOpened>();
  opened->native = &native;
  opened->path = declared.path;
  opened->mode = declared.mode;
  opened->srid = declared.srid;
  std::error_code error;
  if (!std::filesystem::is_regular_file(declared.path, error))
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "CSV file " + declared.path + " is missing");
  opened->file_bytes = std::filesystem::file_size(declared.path, error);
  if (error || opened->file_bytes == 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "CSV file " + declared.path + " is empty");

  auto const stream = stream_of(native);
  auto const resource = native.input_resource();
  std::unique_ptr<::cudf::table> table;
  {
    auto const bytes = read_bytes(native, declared, opened->file_bytes, stream);
    check_structure(native, declared, bytes, stream);
    table = read_file(native, declared, bytes, stream);
    // The transient bytes are freed in stream order after the read.
  }
  auto const view = table->view();
  if (view.num_columns() == 0 || view.num_rows() == 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "CSV file " + declared.path + " has no header row");
  for (auto const& column : view)
    if (column.type().id() != ::cudf::type_id::STRING)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "CSV reader column type");
  opened->rows = static_cast<std::uint64_t>(view.num_rows()) - 1;
  if (opened->rows > native.maximum_rows())
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "CSV file exceeds the per-table row limit");

  auto const names = header_names(view, stream);
  std::unordered_map<std::string_view, std::size_t> by_name;
  for (std::size_t index = 0; index < names.size(); ++index)
    if (!by_name.emplace(names[index], index).second)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "CSV header repeats column '" + names[index] + "'");
  auto const data = ::cudf::slice(view, {1, view.num_rows()})[0];

  std::unordered_set<std::size_t> roles;
  auto const role = [&](std::size_t ordinal) {
    if (!roles.insert(ordinal).second)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV geometry roles repeat a column");
    return ordinal;
  };
  if (declared.mode == CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT ||
      declared.mode == CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB) {
    opened->geometry_column = role(find_column(by_name, declared.geometry_column, "geometry"));
  } else if (declared.mode == CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY) {
    char const* subjects[3] = {"x", "y", "z"};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (declared.ordinates[axis].empty()) continue;
      opened->ordinates[opened->ordinate_count++] =
          role(find_column(by_name, declared.ordinates[axis], subjects[axis]));
    }
  }
  if (declared.mode != CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_NONE &&
      by_name.contains(declared.geometry_name))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "CSV geometry name '" + declared.geometry_name +
                          "' equals a CSV column name");

  // Geometry columns are not inferred: WKT/HEX_WKB text stays TEXT, and a
  // POINT_XY ordinate is FLOAT64 when the exact parser accepts every present
  // row (its values then serve every Point decode) and TEXT otherwise.
  auto owned = table->release();
  table.reset();
  auto const ordinate = [&](std::size_t index) {
    return std::find(opened->ordinates, opened->ordinates + opened->ordinate_count, index) !=
           opened->ordinates + opened->ordinate_count;
  };
  auto const geometry = declared.mode == CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT ||
                        declared.mode == CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB;
  std::uint64_t resident = 0;
  for (std::size_t index = 0; index < names.size(); ++index) {
    auto const rows = data.column(static_cast<::cudf::size_type>(index));
    auto type = CsvValueType::text;
    std::unique_ptr<::cudf::column> converted;
    if (ordinate(index)) {
      converted = decimal_column(native, rows, stream, resource);
      if (converted) type = CsvValueType::float64;
    } else if (!(geometry && index == opened->geometry_column)) {
      converted = infer_column(native, rows, type, stream, resource);
    }
    if (converted) {
      opened->data.push_back(converted->view());
      resident += converted->alloc_size();
      owned[index].reset();  // stream-ordered: the conversion is enqueued first
    } else {
      opened->data.push_back(rows);
      resident += owned[index]->alloc_size();
    }
    opened->text.push_back(std::move(owned[index]));
    opened->typed.push_back(std::move(converted));
    opened->types.push_back(type);
    opened->columns.push_back(attribute_metadata(names[index], type));
  }
  try {
    opened->reservation = std::make_unique<persistent_input_reservation>(
        native.admit_input({resident, {}}));
  } catch (memory_error const& failure) {
    throw StatusError(
        failure.code() == memory_error_code::resource_initialization_failed
            ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
            : CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
        "CSV input memory envelope");
  }
  if (declared.mode != CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_NONE)
    opened->columns.push_back(geometry_metadata(declared.geometry_name, declared.mode,
                                                declared.srid,
                                                opened->ordinate_count == 3));
  require_cuda(cudaStreamSynchronize(stream.get()), "CSV source open");
  return opened;
}

TableTextIndex append_text(TablePreflight& result, std::string_view value) {
  auto const offset = result.text.size();
  result.text.insert(result.text.end(), value.begin(), value.end());
  return {offset, value.size()};
}

NativeDeviceAllocationEvidence evidence(void const* pointer,
                                        std::uint64_t bytes) noexcept {
  if (pointer == nullptr || bytes == 0) return {};
  auto const base = reinterpret_cast<std::uintptr_t>(pointer);
  return {base, bytes, base};
}

struct Projection final {
  std::string input_id;
  std::string row_domain_name;
  std::vector<std::size_t> fields;  // CSV column ordinals, projection order
};

Projection validate_projection(CsvOpened const& opened,
                               cugeo_geometry_cudf_parquet_projection const& descriptor) {
  require_header(descriptor, "CSV projection");
  if (!reserved_zero(descriptor.reserved, std::size(descriptor.reserved)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "CSV projection");
  if ((descriptor.column_count == 0) != (descriptor.columns == nullptr))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV projected columns");
  if (descriptor.column_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "CSV projected columns");
  Projection result;
  result.input_id = descriptor.input_id.size == 0
                        ? opened.path
                        : copy_text(descriptor.input_id, "CSV input id");
  result.row_domain_name = descriptor.row_domain_name.size == 0
                               ? result.input_id
                               : copy_text(descriptor.row_domain_name, "CSV row domain");
  auto const attributes = opened.data.size();
  std::unordered_map<std::string_view, std::size_t> by_name;
  for (std::size_t index = 0; index < attributes; ++index)
    by_name.emplace(opened.columns[index].name, index);
  std::vector<bool> seen(attributes);
  for (std::uint64_t index = 0; index < descriptor.column_count; ++index) {
    auto const name = copy_text(descriptor.columns[index], "CSV column name", true);
    if (opened.columns.size() > attributes && name == opened.columns.back().name)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "the CSV geometry column has no byte representation; "
                        "decode it with cugeo_geometry_cudf_csv_source_decode_geometry");
    auto const found = by_name.find(name);
    if (found == by_name.end())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "missing CSV projected column");
    if (seen[found->second])
      throw StatusError(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "duplicate CSV projected column");
    seen[found->second] = true;
    result.fields.push_back(found->second);
  }
  return result;
}

// Each read returns fresh columns: a scanner table owns its columns
// exclusively (it may release a column's storage), so the source's resident
// columns are copied, never shared. The copy is a device memcpy; nothing is
// parsed again.
std::unique_ptr<::cudf::column> copy_column(::cudf::column_view view, ::cuda::stream_ref stream,
                                          rmm::device_async_resource_ref resource) {
  return std::make_unique<::cudf::column>(view, stream, resource);
}

Unpublished<cugeo_geometry_cudf_table> projected_table(cugeo_geometry_cudf_context* context, NativeContextState& native,
                                         CsvOpened const& opened, Projection const& projection,
                                         std::vector<std::unique_ptr<::cudf::column>> columns,
                                         ::cuda::stream_ref stream) {
  auto const rows = opened.rows;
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
  for (std::size_t index = 0; index < projection.fields.size(); ++index) {
    auto const& meta = opened.columns[projection.fields[index]];
    auto const view = table->view().column(static_cast<::cudf::size_type>(index));
    if (static_cast<std::uint64_t>(view.size()) != rows)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "CSV column row count");
    selected.columns.push_back(meta);
    auto const field_id = static_cast<std::uint32_t>(index + 1);
    auto const mask_bytes =
        view.nullable() ? static_cast<std::uint64_t>(::cudf::bitmask_allocation_size_bytes(
                              view.offset() + view.size()))
                        : 0;
    NativeOrdinaryField field{field_id, meta.logical_type, meta.nullable,
                              static_cast<std::uint64_t>(view.null_count()), view};
    auto const bytes = parquet_byte_span(view, false, stream);
    if (bytes.offsets != nullptr) {
      field.text_offsets_allocation = evidence(bytes.offsets, bytes.offsets_bytes);
      field.text_chars_allocation = evidence(bytes.chars, bytes.chars_bytes);
    } else if (::cudf::is_fixed_width(view.type())) {
      field.values_allocation = evidence(
          view.head(), static_cast<std::uint64_t>(view.size()) * ::cudf::size_of(view.type()));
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
    record.layout = bytes.offsets != nullptr ? CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT
                                             : CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    record.field_name = append_text(preflight, meta.name);
    record.row_count = rows;
    record.column_version = next_identity();
    record.column_owner = preflight.table_owner;
    preflight.field_index.emplace(field_id, TableFieldIndexEntry{false, index});
    preflight.columns.push_back(record);
  }
  auto native_table =
      adopt_parquet_table(native, std::move(table), std::move(selected), std::move(fields));
  return Unpublished<cugeo_geometry_cudf_table>{
      copy_native_table(context, preflight, std::move(native_table))};
}

char const* decimal_reason(std::uint8_t status) noexcept {
  switch (status) {
    case CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_INVALID_NUMBER: return "invalid decimal number";
    case CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_NONFINITE: return "value is not finite in binary64";
    case CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_BAD_OFFSETS: return "invalid offset";
    default: return "rejected ordinate";
  }
}

std::vector<std::uint8_t> download_statuses(rmm::device_buffer const& statuses,
                                            ::cuda::stream_ref stream) {
  std::vector<std::uint8_t> host(statuses.size());
  download(host.data(), statuses.data(), host.size(), stream);
  return host;
}

cugeo_geometry_cuda_geometry* decode_points(cugeo_geometry_cudf_context& context, NativeContextState& native,
                              CsvOpened const& opened, std::uint32_t kind,
                              cugeo_geometry_cuda_geometry_identity identity, bool admit,
                              cugeo_geometry_cudf_csv_geometry_report* report, PendingRejections& rejections,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref resource) {
  if (kind != CUGEO_GEOMETRY_CUDA_POINT && kind != CUGEO_GEOMETRY_CUDA_ANY)
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                      "CSV POINT_XY geometry is Points; request CUGEO_GEOMETRY_CUDA_POINT or CUGEO_GEOMETRY_CUDA_ANY");
  if (report) report->status_domain = CUGEO_GEOMETRY_CUDF_CSV_STATUS_DECIMAL;
  auto const rows = opened.rows;
  auto const count = opened.ordinate_count;
  auto const dimensions = count == 3 ? GeoArrowDimensions::xyz : GeoArrowDimensions::xy;
  // A Point is NULL when any ordinate is NULL; the children carry no nulls.
  auto const import_points = [&](std::vector<::cudf::column_view> const& ordinates) {
    std::vector<::cudf::column_view> children;
    for (auto const& view : ordinates)
      children.emplace_back(::cudf::data_type{::cudf::type_id::FLOAT64}, view.size(), view.head(),
                            nullptr, 0);
    auto [mask, nulls] = ::cudf::bitmask_and(::cudf::table_view{ordinates}, stream, resource);
    ::cudf::column_view const points{::cudf::data_type{::cudf::type_id::STRUCT},
                                   static_cast<::cudf::size_type>(rows),
                                   nullptr,
                                   nulls == 0 ? nullptr
                                              : static_cast<::cudf::bitmask_type const*>(mask.data()),
                                   nulls,
                                   0,
                                   children};
    return import_geoarrow_column(native.spatial_context(), points, GeoArrowFamily::point,
                                  dimensions, CUGEO_GEOMETRY_CUDA_POINT, identity, native.device_ordinal(),
                                  stream);
  };
  if (std::all_of(opened.ordinates, opened.ordinates + count, [&](std::size_t ordinal) {
        return opened.types[ordinal] == CsvValueType::float64;
      })) {
    // Every ordinate was parsed at open: borrow its values.
    std::vector<::cudf::column_view> ordinates;
    for (std::size_t axis = 0; axis < count; ++axis)
      ordinates.push_back(opened.data[opened.ordinates[axis]]);
    if (report) report->row_statuses_final = 1;
    return import_points(ordinates);
  }
  // Some ordinate holds a row the parser rejects (it stayed TEXT): parse
  // those ordinates again for their per-row statuses (and, under admit,
  // their values), and fail, or under admit lay each row with a rejected
  // ordinate out as a NULL Point.
  std::vector<std::unique_ptr<rmm::device_buffer>> statuses(count);
  std::vector<rmm::device_buffer> values(count);
  std::unique_ptr<::cudf::column> combined;
  for (std::size_t axis = 0; axis < count; ++axis) {
    if (opened.types[opened.ordinates[axis]] != CsvValueType::text) continue;
    statuses[axis] = std::make_unique<rmm::device_buffer>(rows, stream, resource);
    if (admit) values[axis] = rmm::device_buffer{rows * sizeof(double), stream, resource};
    auto const parsed = parse_decimal(
        native, opened.data[opened.ordinates[axis]],
        admit ? static_cast<double*>(values[axis].data()) : nullptr,
        static_cast<std::uint8_t*>(statuses[axis]->data()), true, stream);
    if (parsed.status != CUGEO_GEOMETRY_CUDA_SUCCESS)
      throw StatusError(parsed.mapped, parsed.message);
  }
  // Each row's highest ordinate status: at or above FIRST_FAILURE exactly
  // when some ordinate of the row is rejected.
  auto const status_view = [&](std::size_t axis) {
    return ::cudf::column_view{::cudf::data_type{::cudf::type_id::UINT8},
                             static_cast<::cudf::size_type>(rows), statuses[axis]->data(),
                             nullptr, 0};
  };
  for (std::size_t axis = 0; axis < count; ++axis) {
    if (!statuses[axis]) continue;
    combined = combined
                   ? ::cudf::binary_operation(combined->view(), status_view(axis),
                                            ::cudf::binary_operator::NULL_MAX,
                                            ::cudf::data_type{::cudf::type_id::UINT8}, stream,
                                            resource)
                   : std::make_unique<::cudf::column>(status_view(axis), stream, resource);
  }
  auto mask = std::move(combined->release().data);
  auto const flagged =
      complete_rejected_rows(enqueue_rejected_rows(native, *mask, rows, CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_FIRST_FAILURE, false, 0, stream).get(), stream);
  if (flagged.rows == 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "CSV ordinate column changed after open");
  // The lowest rejected row's first rejected ordinate.
  std::uint32_t first_status = 0, first_column = 0;
  for (std::size_t axis = 0; axis < count; ++axis) {
    if (!statuses[axis]) continue;
    std::uint8_t status = 0;
    download(&status, static_cast<std::uint8_t const*>(statuses[axis]->data()) + flagged.first_row,
             1, stream);
    if (status < CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_FIRST_FAILURE) continue;
    first_status = status;
    first_column = static_cast<std::uint32_t>(axis);
    break;
  }
  if (report) {
    report->row_statuses_final = 1;
    report->failed_rows = flagged.rows;
    report->first_failure_row = flagged.first_row;
    report->first_failure_status = first_status;
    report->first_failure_column = first_column;
  }
  char const* axes[3] = {"x", "y", "z"};
  auto const message = "invalid CSV point row " + std::to_string(flagged.first_row) + ": " +
                       axes[first_column] + " ordinate: " +
                       decimal_reason(static_cast<std::uint8_t>(first_status)) + " (" +
                       std::to_string(flagged.rows) + " failing rows)";
  if (!admit) throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, message.c_str());
  // A parsed ordinate is valid exactly when its status is VALID.
  std::vector<rmm::device_buffer> masks;
  std::vector<::cudf::column_view> ordinates;
  for (std::size_t axis = 0; axis < count; ++axis) {
    if (!statuses[axis]) {
      ordinates.push_back(opened.data[opened.ordinates[axis]]);
      continue;
    }
    auto const valid = ::cudf::binary_operation(
        status_view(axis), ::cudf::numeric_scalar<std::uint8_t>{CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_VALID, true, stream},
        ::cudf::binary_operator::EQUAL, ::cudf::data_type{::cudf::type_id::BOOL8}, stream, resource);
    auto [bits, nulls] = ::cudf::bools_to_mask(valid->view(), stream, resource);
    masks.push_back(std::move(*bits));
    ordinates.emplace_back(::cudf::data_type{::cudf::type_id::FLOAT64},
                           static_cast<::cudf::size_type>(rows), values[axis].data(),
                           static_cast<::cudf::bitmask_type const*>(masks.back().data()),
                           static_cast<::cudf::size_type>(rows) - nulls);
  }
  auto* decoded = import_points(ordinates);
  Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> unpublished{decoded};
  rejections.hold(context, std::move(mask), rows, flagged, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, message);
  cugeo_geometry_cuda_geometry* published{};
  unpublished.publish(&published);
  return published;
}

cugeo_geometry_cuda_geometry* decode_wkt(cugeo_geometry_cudf_context& context, NativeContextState& native,
                           CsvOpened const& opened, std::uint32_t kind,
                           cugeo_geometry_cuda_geometry_identity identity, bool explicit_srid, bool admit,
                           cugeo_geometry_cudf_csv_geometry_report* report, PendingRejections& rejections,
                           ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  cugeo_geometry_cudf_csv_geometry_report local_report{};
  if (report == nullptr) report = &local_report;
  report->status_domain = CUGEO_GEOMETRY_CUDF_CSV_STATUS_WKT;
  auto const view = opened.data[opened.geometry_column];
  auto const rows = opened.rows;
  auto const text = text_column(view, stream);
  auto statuses = std::make_unique<rmm::device_buffer>(rows, stream, resource);
  cugeo_geometry_cuda_cuda_wkt_column_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkt_column_desc);
  desc.kind = kind;
  desc.flags = text.bytes.offset_width == 8 ? std::uint32_t{CUGEO_GEOMETRY_CUDA_WKT_OFFSETS_INT64} : 0u;
  if (explicit_srid) desc.flags |= CUGEO_GEOMETRY_CUDA_WKT_EXPLICIT_SRID;
  desc.rows = rows;
  desc.chars = text.bytes.chars;
  desc.chars_bytes = text.bytes.chars_bytes;
  desc.offsets = text.bytes.offsets;
  desc.offsets_bytes = text.bytes.offsets_bytes;
  if (text.validity.bits != nullptr) {
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
    desc.validity = text.validity.bits;
    desc.validity_bytes = text.validity.bytes;
    desc.validity_bit_offset = text.validity.bit_offset;
  }
  if (rows != 0) {
    desc.row_status = static_cast<std::uint8_t*>(statuses->data());
    desc.row_status_bytes = rows;
  }
  desc.identity = identity;
  desc.cuda_context = native.cuda_context();
  desc.producer_stream = native.execution_stream();
  desc.device_ordinal = native.device_ordinal();
  cugeo_geometry_cuda_geometry* decoded{};
  cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  auto status = cugeo_geometry_cuda_geometry_decode_wkt_device(native.spatial_context(), &desc, &decoded,
                                                 &stats, &diagnostic);
  // Under the option a decode that malformed text failed decodes again,
  // returning such rows as NULL rows; one that rejects none runs as without
  // the option.
  auto const admitted = admit && rows != 0 && status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
  if (admitted) {
    desc.flags |= CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED;
    decoded = nullptr;
    stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    status = cugeo_geometry_cuda_geometry_decode_wkt_device(native.spatial_context(), &desc, &decoded, &stats,
                                              &diagnostic);
  }
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && decoded != nullptr) {
    Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> unpublished{decoded};
    if (report) report->row_statuses_final = 1;
    if (admitted) {
      // The rows rejected as malformed text, returned as NULL rows: the
      // decode fails on any other rejection.
      auto const flagged =
          complete_rejected_rows(enqueue_rejected_rows(native, *statuses, rows, CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED, false, 0, stream).get(), stream);
      if (flagged.rows == 0) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "WKT decode under CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED rejected no row");
      }
      if (report) {
        report->failed_rows = flagged.rows;
        report->first_failure_row = flagged.first_row;
        report->first_failure_status = flagged.first_status;
      }
      rejections.hold(context, std::move(statuses), rows, flagged,
                      map_geometry_decode_status(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, identity.srid),
                      spatial_message(diagnostic, "CugeoGeometryCuda WKT decode"));
    }
    cugeo_geometry_cuda_geometry* published{};
  unpublished.publish(&published);
  return published;
  }
  if (report && rows != 0 &&
      (status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR || status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH ||
       status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED)) {
    // A row rejection leaves every row status final; a column-level failure
    // (bad offsets) names no row.
    auto const host = download_statuses(*statuses, stream);
    std::uint64_t failed = 0;
    for (std::uint64_t row = 0; row < rows; ++row) {
      if (host[row] < CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED) continue;
      if (failed++ == 0) {
        report->first_failure_row = row;
        report->first_failure_status = host[row];
      }
    }
    if (failed != 0 && std::none_of(host.begin(), host.end(), [](std::uint8_t value) {
          return value == CUGEO_GEOMETRY_CUDA_WKT_ROW_BAD_OFFSETS;
        })) {
      report->row_statuses_final = 1;
      report->failed_rows = failed;
    } else {
      report->first_failure_row = 0;
      report->first_failure_status = 0;
    }
  }
  auto const failure = encoded_label_gap(identity, explicit_srid) &&
      report->row_statuses_final == 1 && report->failed_rows != 0 &&
      report->first_failure_status == CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH
      ? GeometryDecodeFailure::EncodedSrid : GeometryDecodeFailure::Unspecified;
  throw StatusError(map_geometry_decode_status(status, identity.srid, failure),
                    spatial_message(diagnostic, "CugeoGeometryCuda WKT decode"));
}

cugeo_geometry_cuda_geometry* decode_hex(cugeo_geometry_cudf_context& context, NativeContextState& native,
                           CsvOpened const& opened, std::uint32_t kind,
                           cugeo_geometry_cuda_geometry_identity identity, bool explicit_srid, bool admit,
                           cugeo_geometry_cudf_csv_geometry_report* report, PendingRejections& rejections,
                           ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  if (report) report->status_domain = CUGEO_GEOMETRY_CUDF_CSV_STATUS_WKB;
  auto const view = opened.data[opened.geometry_column];
  auto const text = text_column(view, stream);
  cugeo_geometry_cuda_cuda_wkb_column_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
  desc.kind = kind;
  desc.flags = CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX;
  if (explicit_srid) desc.flags |= CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID;
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  std::unique_ptr<::cudf::column> empty_offsets;
  if (auto const described = cugeo::geometry::cudf_interop::describe_wkb_column(
          view, text.bytes, stream, resource, &desc, &empty_offsets, &diagnostic);
      described != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw StatusError(map_geometry_decode_status(described, identity.srid),
                      spatial_message(diagnostic, "CugeoGeometryCuda hex WKB decode"));
  desc.identity = identity;
  desc.cuda_context = native.cuda_context();
  desc.producer_stream = native.execution_stream();
  desc.device_ordinal = native.device_ordinal();
  cugeo_geometry_cuda_cuda_wkb_decode_report summary = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
  desc.report = &summary;
  std::unique_ptr<rmm::device_buffer> statuses;
  if (admit && desc.rows != 0) {
    statuses = std::make_unique<rmm::device_buffer>(desc.rows, stream, resource);
    desc.flags |= CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED;
    desc.row_status = static_cast<cugeo_geometry_cuda_wkb_row_status*>(statuses->data());
    desc.row_status_bytes = desc.rows;
  }
  cugeo_geometry_cuda_geometry* decoded{};
  cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  auto const status = cugeo_geometry_cuda_geometry_decode_wkb_device(native.spatial_context(), &desc,
                                                       &decoded, &stats, &diagnostic);
  if (report) {
    report->row_statuses_final = summary.row_statuses_final;
    report->failed_rows = summary.failed_rows;
    report->first_failure_row = summary.first_failure_row;
    report->first_failure_status = summary.first_failure_status;
  }
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS && decoded != nullptr) {
    Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> unpublished{decoded};
    if (statuses && summary.failed_rows != 0) {
      auto const flagged = complete_rejected_rows(enqueue_rejected_rows(native, *statuses, desc.rows,
                                              CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE, false, 0, stream).get(), stream);
      if (flagged.rows == 0)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "hex WKB rejections without a status");
      rejections.hold(context, std::move(statuses), desc.rows, flagged,
                      wkb_decode_status(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, desc),
                      spatial_message(diagnostic, "CugeoGeometryCuda hex WKB decode"));
    }
    cugeo_geometry_cuda_geometry* published{};
  unpublished.publish(&published);
  return published;
  }
  throw StatusError(wkb_decode_status(status, desc),
                    spatial_message(diagnostic, "CugeoGeometryCuda hex WKB decode"));
}

template <class Source>
struct HeldReference final {
  Source* value;
  explicit HeldReference(Source* source) : value(source) { value->retain(); }
  HeldReference(HeldReference const&) = delete;
  HeldReference& operator=(HeldReference const&) = delete;
  ~HeldReference() { value->release(); }
};

}

cugeo_geometry_cudf_status runtime_csv_source_open(cugeo_geometry_cudf_context* context,
                                     cugeo_geometry_cudf_csv_source_desc const* descriptor,
                                     cugeo_geometry_cudf_csv_source** output,
                                     cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr || output == nullptr || !process_usable(context))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV source open");
    if (descriptor == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null CSV source descriptor");
    auto const declared = validate_descriptor(*descriptor);
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr || native->spatial_context() == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "CSV source context");
    configure_kvikio_once(*native);
    auto scope = native->primary_scope();
    auto opened = inspect(*native, declared);
    Unpublished<cugeo_geometry_cudf_csv_source> source{
        allocate_object<cugeo_geometry_cudf_csv_source>(context->memory_resource(), context, std::move(opened))};
    scope.finish();
    source.publish(output);
  });
}

void runtime_csv_source_retain(cugeo_geometry_cudf_csv_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->retain();
}
void runtime_csv_source_release(cugeo_geometry_cudf_csv_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->release();
}

cugeo_geometry_cudf_status runtime_csv_source_get_info(cugeo_geometry_cudf_csv_source* source,
                                         cugeo_geometry_cudf_csv_source_info* output,
                                         cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV source info");
    auto const& opened = source->opened();
    output->row_count = opened.rows;
    output->column_count = opened.columns.size();
    output->geometry_mode = opened.mode;
    output->srid = opened.srid;
    output->path = borrowed_bytes(opened.path);
    output->file_bytes = opened.file_bytes;
  });
}

cugeo_geometry_cudf_status runtime_csv_source_get_column_info(cugeo_geometry_cudf_csv_source* source,
                                                std::uint64_t ordinal,
                                                cugeo_geometry_cudf_parquet_column_info* output,
                                                cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id() ||
        ordinal >= source->opened().columns.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV source column");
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

cugeo_geometry_cudf_status runtime_csv_source_read(cugeo_geometry_cudf_csv_source* source,
                                     cugeo_geometry_cudf_parquet_projection const* descriptor,
                                     cugeo_geometry_cudf_table** output,
                                     cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !descriptor || !output || source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV source read");
    HeldReference held{source};
    auto const& opened = source->opened();
    auto const projection = validate_projection(opened, *descriptor);
    auto* context = source->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "CSV context");
    auto scope = native->primary_scope();
    auto const stream = stream_of(*native);
    auto const resource = native->input_resource();
    std::vector<std::unique_ptr<::cudf::column>> columns;
    for (auto const ordinal : projection.fields)
      columns.push_back(copy_column(opened.data[ordinal], stream, resource));
    auto table = projected_table(context, *native, opened, projection, std::move(columns), stream);
    scope.finish();
    table.publish(output);
  });
}

cugeo_geometry_cudf_status runtime_csv_source_decode_geometry(
    cugeo_geometry_cudf_csv_source* source, std::uint32_t kind, cugeo_geometry_cudf_source_geometry_decode_flags decode_flags,
    void const* identity, cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections* rejections,
    void** geometry, void* geometry_info, cugeo_geometry_cudf_csv_geometry_report* report,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !identity || !geometry || !geometry_info ||
        source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV geometry decode");
    auto const admit = admit_rejected(options, rejections, "CSV geometry decode");
    HeldReference held{source};
    auto const& opened = source->opened();
    if (opened.mode == CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_NONE)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV source has no geometry");
    if (kind != CUGEO_GEOMETRY_CUDA_POINT && kind != CUGEO_GEOMETRY_CUDA_REGION && kind != CUGEO_GEOMETRY_CUDA_ANY)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CSV geometry kind");
    cugeo_geometry_cuda_geometry_identity declared{};
    std::memcpy(&declared, identity, sizeof(declared));
    auto const explicit_srid = source_geometry_explicit_srid(decode_flags);
    if (!explicit_srid && declared.srid != opened.srid)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "CSV geometry identity SRID differs from the declared SRID");
    auto* context = source->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr || native->spatial_context() == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "CSV geometry context");
    auto scope = native->primary_scope();
    auto const stream = stream_of(*native);
    auto const resource = native->input_resource();
    cugeo_geometry_cuda_geometry* decoded{};
    PendingRejections pending;
    switch (opened.mode) {
      case CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY:
        decoded = decode_points(*context, *native, opened, kind, declared, admit, report,
                                pending, stream, resource);
        break;
      case CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT:
        decoded = decode_wkt(*context, *native, opened, kind, declared, explicit_srid, admit, report,
                             pending, stream, resource);
        break;
      default:
        decoded = decode_hex(*context, *native, opened, kind, declared, explicit_srid, admit, report,
                             pending, stream, resource);
        break;
    }
    Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> unpublished{decoded};
    auto* info = static_cast<cugeo_geometry_cuda_geometry_info*>(geometry_info);
    cugeo_geometry_cuda_diagnostic spatial_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    if (cugeo_geometry_cuda_geometry_get_info(native->spatial_context(), decoded, info,
                                &spatial_diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        spatial_message(spatial_diagnostic, "CugeoGeometryCuda CSV geometry info"));
    scope.finish();
    if (admit) pending.publish(*rejections);
    unpublished.publish(geometry);
  });
}

}
