// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geoarrow_ingest.hpp"

#include "api_boundary.hpp"
#include "arrow_table_import.hpp"
#include "cuda_failure.hpp"
#include "spatial_status.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>

#include <cuda_runtime_api.h>

#include <array>
#include <cstring>
#include <deque>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::size_t kMaximumMetadataEntries = 64;
constexpr std::size_t kMaximumMetadataText = std::size_t{1} << 24;

// The SDK import never calls release callbacks, but Arrow requires released
// structures to be distinguishable, so every record carries a no-op one.
void release_schema(ArrowSchema* schema) noexcept { schema->release = nullptr; }
void release_array(ArrowArray* array) noexcept { array->release = nullptr; }

char const* extension_of(GeoArrowFamily family)
{
  switch (family) {
    case GeoArrowFamily::point: return "geoarrow.point";
    case GeoArrowFamily::linestring: return "geoarrow.linestring";
    case GeoArrowFamily::polygon: return "geoarrow.polygon";
    case GeoArrowFamily::multipoint: return "geoarrow.multipoint";
    case GeoArrowFamily::multilinestring: return "geoarrow.multilinestring";
    case GeoArrowFamily::multipolygon: return "geoarrow.multipolygon";
    case GeoArrowFamily::wkb: break;
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                    "geoarrow.wkb columns are decoded, not imported");
}

std::uint8_t depth_of(GeoArrowFamily family) noexcept
{
  switch (family) {
    case GeoArrowFamily::point: return 0;
    case GeoArrowFamily::linestring:
    case GeoArrowFamily::multipoint: return 1;
    case GeoArrowFamily::polygon:
    case GeoArrowFamily::multilinestring: return 2;
    default: return 3;
  }
}

std::vector<char const*> ordinate_names(GeoArrowDimensions dimensions)
{
  switch (dimensions) {
    case GeoArrowDimensions::xy: return {"x", "y"};
    case GeoArrowDimensions::xyz: return {"x", "y", "z"};
    case GeoArrowDimensions::xym: return {"x", "y", "m"};
    case GeoArrowDimensions::xyzm: return {"x", "y", "z", "m"};
    case GeoArrowDimensions::unknown: break;
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoArrow column dimensions");
}

[[noreturn]] void import_failure(cugeo_geometry_cuda_status status, std::int32_t declared_srid,
                                 cugeo_geometry_cuda_diagnostic const& diagnostic)
{
  throw StatusError(map_geometry_decode_status(status, declared_srid),
                    spatial_diagnostic_message(diagnostic,
                                               "CugeoGeometryCuda GeoArrow import"));
}

void admit(ArrowSchema const& schema, GeoArrowFamily const* family,
           GeoArrowDimensions const* dimensions)
{
  auto const layout =
      recognize_geoarrow_layout(schema, arrow_metadata_blob(schema.metadata));
  if (!layout.has_value()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "field is not a GeoArrow geometry");
  }
  for (auto const list : layout->list_layouts) {
    if (list == GeoArrowListLayout::view) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "GeoArrow list-view layout");
    }
  }
  if (layout->wkb == GeoArrowWkbLayout::binary_view) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "GeoArrow binary-view WKB");
  }
  if ((family != nullptr && layout->family != *family) ||
      (dimensions != nullptr && layout->dimensions != *dimensions)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exported GeoArrow layout");
  }
}

cugeo_geometry_cuda_geometry* run_import(cugeo_geometry_cuda_context* spatial_context,
                           cugeo_geometry_cuda_cuda_geoarrow_desc const& descriptor)
{
  cugeo_geometry_cuda_geometry* geometry{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto const status = cugeo_geometry_cuda_geometry_import_arrow_device(
      spatial_context, &descriptor, &geometry, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || geometry == nullptr) {
    if (geometry != nullptr) cugeo_geometry_cuda_geometry_release(geometry);
    import_failure(status, descriptor.identity.srid, diagnostic);
  }
  return geometry;
}

// Arrow C records over one libcudf view tree. Storage is stable (deques) and
// lives until the blocking import returns.
class Exporter final {
 public:
  std::pair<ArrowSchema*, ArrowArray*> list(::cudf::column_view const& view,
                                            bool top,
                                            std::pair<ArrowSchema*, ArrowArray*> child)
  {
    if (view.type().id() != ::cudf::type_id::LIST || view.num_children() != 2) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow list level");
    }
    auto const offsets = view.child(0);
    char const* format{};
    void const* data{};
    if (offsets.type().id() == ::cudf::type_id::INT32) {
      format = "+l";
      data = offsets.data<std::int32_t>();
    } else if (offsets.type().id() == ::cudf::type_id::INT64) {
      format = "+L";
      data = offsets.data<std::int64_t>();
    } else {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow list offsets");
    }
    if (offsets.nullable() && offsets.null_count() != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow list offsets");
    }
    auto* schema = new_schema(format, top ? "geometry" : "item", top);
    auto* array = new_array(view, top, {validity(view, top), data});
    link(schema, array, {child});
    return {schema, array};
  }

  explicit Exporter(::cuda::stream_ref stream) : stream_(stream) {}

  std::pair<ArrowSchema*, ArrowArray*> geometry(::cudf::column_view const& column,
                                                GeoArrowFamily family,
                                                GeoArrowDimensions dimensions,
                                                std::string_view name = "geometry") {
    auto const depth = depth_of(family);
    std::array<::cudf::column_view, 3> levels{};
    auto current = column;
    for (std::uint8_t level = 0; level < depth; ++level) {
      if (current.type().id() != ::cudf::type_id::LIST || current.num_children() != 2)
        throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow list level");
      levels[level] = current;
      current = current.child(1);
    }
    auto exported = coordinates(current, dimensions, depth == 0);
    for (int level = int{depth} - 1; level >= 0; --level)
      exported = list(levels[static_cast<std::size_t>(level)], level == 0, exported);
    set_metadata(exported.first, geoarrow_storage_metadata(extension_of(family)));
    admit(*exported.first, &family, &dimensions);
    strings_.emplace_back(name);
    exported.first->name = strings_.back().c_str();
    return exported;
  }

  std::pair<ArrowSchema*, ArrowArray*> coordinates(
      ::cudf::column_view const& view, GeoArrowDimensions dimensions, bool top)
  {
    auto const names = ordinate_names(dimensions);
    if (view.type().id() != ::cudf::type_id::STRUCT ||
        view.num_children() != static_cast<::cudf::size_type>(names.size())) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow coordinate struct");
    }
    std::vector<std::pair<ArrowSchema*, ArrowArray*>> children;
    for (::cudf::size_type index = 0; index < view.num_children(); ++index) {
      auto const ordinate = view.child(index);
      if (ordinate.type().id() != ::cudf::type_id::FLOAT64) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow ordinate type");
      }
      auto* schema = new_schema("g", names[static_cast<std::size_t>(index)], false);
      admit_ordinate_nulls(view, ordinate);
      auto* array = new_array(ordinate, false,
                              {nullptr, ordinate.head<double>()});
      children.push_back({schema, array});
    }
    auto* schema = new_schema("+s", top ? "geometry" : "vertices", top);
    auto* array = new_array(view, top, {validity(view, top)});
    link(schema, array, children);
    return {schema, array};
  }

  void set_metadata(ArrowSchema* schema, std::string blob)
  {
    strings_.push_back(std::move(blob));
    schema->metadata = strings_.back().data();
  }

 private:
  ArrowSchema* new_schema(char const* format, char const* name, bool nullable)
  {
    schemas_.push_back(ArrowSchema{});
    auto* schema = &schemas_.back();
    schema->format = format;
    schema->name = name;
    schema->flags = nullable ? ARROW_FLAG_NULLABLE : 0;
    schema->release = release_schema;
    return schema;
  }

  ArrowArray* new_array(::cudf::column_view const& view, bool top,
                        std::vector<void const*> buffers)
  {
    buffer_sets_.push_back(std::move(buffers));
    arrays_.push_back(ArrowArray{});
    auto* array = &arrays_.back();
    array->length = view.size();
    array->offset = view.offset();
    array->null_count = top ? view.null_count() : 0;
    array->n_buffers = static_cast<std::int64_t>(buffer_sets_.back().size());
    array->buffers = buffer_sets_.back().data();
    array->release = release_array;
    return array;
  }

  // libcudf superimposes a struct's nulls onto its children, so an ordinate
  // may be null where its coordinate is null; those values are never read
  // and the ordinate is exported without a bitmap. An ordinate null under a
  // valid coordinate is not GeoArrow geometry. `ordinate` is the unsliced
  // child: its row parent.offset() + i belongs to coordinate i.
  void admit_ordinate_nulls(::cudf::column_view const& parent,
                            ::cudf::column_view const& ordinate) const
  {
    if (!ordinate.nullable() || ordinate.null_count() == 0 || parent.size() == 0) {
      return;
    }
    std::vector<::cudf::bitmask_type const*> masks{ordinate.null_mask()};
    std::vector<::cudf::size_type> begins{parent.offset() + ordinate.offset()};
    if (parent.nullable()) {
      masks.push_back(parent.null_mask());
      begins.push_back(parent.offset());
    }
    // Nulls of AND(ordinate, parent) = union of both null sets; it equals the
    // parent's null count exactly when every ordinate null is a parent null.
    auto const [mask, nulls] =
        ::cudf::bitmask_and(masks, begins, parent.size(), stream_);
    static_cast<void>(mask);
    if (nulls != (parent.nullable() ? parent.null_count() : 0)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow nested nulls");
    }
  }

  // Only the geometry level may be null; nested nulls are not GeoArrow
  // geometry and are rejected rather than exported.
  static void const* validity(::cudf::column_view const& view, bool top)
  {
    if (!view.nullable() || view.null_count() == 0) return nullptr;
    if (!top) throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "GeoArrow nested nulls");
    return view.null_mask();
  }

  void link(ArrowSchema* schema, ArrowArray* array,
            std::vector<std::pair<ArrowSchema*, ArrowArray*>> const& children)
  {
    schema_children_.emplace_back();
    array_children_.emplace_back();
    for (auto const& [child_schema, child_array] : children) {
      schema_children_.back().push_back(child_schema);
      array_children_.back().push_back(child_array);
    }
    schema->n_children = static_cast<std::int64_t>(children.size());
    schema->children = schema_children_.back().data();
    array->n_children = static_cast<std::int64_t>(children.size());
    array->children = array_children_.back().data();
  }

  std::deque<ArrowSchema> schemas_;
  std::deque<ArrowArray> arrays_;
  std::deque<std::vector<void const*>> buffer_sets_;
  std::deque<std::vector<ArrowSchema*>> schema_children_;
  std::deque<std::vector<ArrowArray*>> array_children_;
  std::deque<std::string> strings_;
  ::cuda::stream_ref stream_;
};

class Event final {
 public:
  explicit Event(::cuda::stream_ref stream)
  {
    if (auto const status = cudaEventCreateWithFlags(&event_, cudaEventDisableTiming);
        status != cudaSuccess) {
      event_ = nullptr;
      require_cuda(status, "GeoArrow readiness event");
    }
    if (auto const status = cudaEventRecord(event_, stream.get()); status != cudaSuccess) {
      cudaEventDestroy(event_);
      event_ = nullptr;
      require_cuda(status, "GeoArrow readiness event");
    }
  }
  Event(Event const&) = delete;
  Event& operator=(Event const&) = delete;
  ~Event() noexcept
  {
    if (event_ != nullptr) cudaEventDestroy(event_);
  }
  cudaEvent_t* get() noexcept { return &event_; }

 private:
  cudaEvent_t event_{};
};

}

std::string geoarrow_storage_metadata(std::string_view extension)
{
  std::string blob;
  auto const put = [&](std::int32_t value) {
    blob.append(reinterpret_cast<char const*>(&value), sizeof(value));
  };
  constexpr std::string_view key{"ARROW:extension:name"};
  put(1);
  put(static_cast<std::int32_t>(key.size()));
  blob.append(key);
  put(static_cast<std::int32_t>(extension.size()));
  blob.append(extension);
  return blob;
}

std::span<char const> arrow_metadata_blob(char const* metadata)
{
  if (metadata == nullptr) return {};
  auto const take = [&](std::size_t& offset) {
    std::int32_t value{};
    std::memcpy(&value, metadata + offset, sizeof(value));
    offset += sizeof(value);
    if (value < 0) throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "Arrow field metadata");
    return static_cast<std::size_t>(value);
  };
  std::size_t offset{};
  auto const entries = take(offset);
  if (entries > kMaximumMetadataEntries) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "Arrow field metadata entries");
  }
  for (std::size_t entry = 0; entry < 2 * entries; ++entry) {
    auto const length = take(offset);
    if (length > kMaximumMetadataText) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "Arrow field metadata text");
    }
    offset += length;
  }
  return {metadata, offset};
}

cugeo_geometry_cuda_geometry* import_geoarrow_column(
    cugeo_geometry_cuda_context* spatial_context, ::cudf::column_view const& column,
    GeoArrowFamily family, GeoArrowDimensions dimensions, std::uint32_t kind,
    cugeo_geometry_cuda_geometry_identity identity, std::int32_t device_ordinal,
    ::cuda::stream_ref stream)
{
  if (spatial_context == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoArrow column import context");
  }
  Exporter exporter{stream};
  auto exported = exporter.geometry(column, family, dimensions);
  auto* schema = exported.first;

  ArrowDeviceArray device{};
  device.array = *exported.second;
  device.device_type = ARROW_DEVICE_CUDA;
  device.device_id = device_ordinal;
  Event ready{stream};
  device.sync_event = ready.get();
  auto descriptor = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geoarrow_desc>();
  descriptor.kind = kind;
  descriptor.schema = schema;
  descriptor.array = &device;
  descriptor.identity = identity;
  return run_import(spatial_context, descriptor);
}

std::pmr::vector<std::unique_ptr<::cudf::column>> normalize_geoarrow_columns(
    NativeContextState& native, std::span<GeoArrowInput const> columns,
    ::cuda::stream_ref stream, std::pmr::memory_resource* resource) {
  Exporter exporter{stream};
  std::vector<ArrowSchema*> fields;
  std::vector<ArrowArray*> arrays;
  fields.reserve(columns.size());
  arrays.reserve(columns.size());
  for (auto const& column : columns) {
    auto const [schema, array] = exporter.geometry(
        column.column, column.family, column.dimensions, std::to_string(fields.size()));
    fields.push_back(schema);
    arrays.push_back(array);
  }
  return normalize_geoarrow_device_columns(native, fields, arrays, resource);
}

cugeo_geometry_cuda_geometry* import_geoarrow_descriptor(
    cugeo_geometry_cuda_context* spatial_context, cugeo_geometry_cuda_cuda_geoarrow_desc const& descriptor)
{
  if (spatial_context == nullptr || descriptor.schema == nullptr ||
      descriptor.array == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoArrow import bridge");
  }
  admit(*descriptor.schema, nullptr, nullptr);
  return run_import(spatial_context, descriptor);
}

cugeo_geometry_cuda_geometry* import_geoarrow_descriptor(
    cugeo_geometry_cuda_context* spatial_context, cugeo_geometry_cuda_cuda_geoarrow_desc const& descriptor,
    ::cuda::stream_ref stream, std::uint64_t* failure)
{
  if (descriptor.array == nullptr || descriptor.array->sync_event != nullptr ||
      failure == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoArrow import bridge");
  }
  auto ordered = descriptor;
  ordered.stream = reinterpret_cast<CUstream>(stream.get());
  ordered.failure = failure;
  return import_geoarrow_descriptor(spatial_context, ordered);
}

}
