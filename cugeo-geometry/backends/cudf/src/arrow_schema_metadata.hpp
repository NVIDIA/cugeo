// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/arrow_c_abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <span>
#include <string_view>
#include <vector>

namespace cugeo::geometry::cudf::detail {

struct ArrowFieldMetadataSpec final {
  std::uint32_t field_id{};
  std::uint32_t logical_type{};
  std::uint32_t nullable{};
  std::span<std::uint8_t const> name{};
  cugeo_geometry_cudf_identity column_owner{};
  cugeo_geometry_cudf_identity column_version{};
  std::uint32_t layout{};
  std::int32_t decimal_precision{};
  std::int32_t decimal_scale{};
  std::uint32_t time_unit{};
  std::uint32_t timestamp_adjusted_to_utc{};
  std::uint32_t geometry_type{};
  std::int32_t srid{};
  std::uint32_t decimal_width{};
  std::uint32_t geometry_crs_state{};
};

// The bytes of one value of Decimal `field` as the export publishes it: its
// stored width (decimal_value_bytes), or 16 under CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128.
// A precision or scale the result ABI does not admit, or another
// decimal_width, throws CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE.
[[nodiscard]] std::uint64_t arrow_decimal_bytes(ArrowFieldMetadataSpec const&);

// The Arrow format string of a result field: as libcudf's to_arrow_schema
// writes it for the export view (`published` false) and as the export
// publishes it (`published` true; Binary and encoded Geometry become
// large_binary). A Decimal is decimal64 ("d:p,s,64") or decimal128 ("d:p,s")
// as arrow_decimal_bytes selects. A GEOMETRY_GEOARROW field is libcudf's childless struct
// placeholder ("+s") and publishes its GeoArrow top level ("+s" for a Point,
// else "+L").
// Writes into `storage` and returns a view of it; an unsupported type throws
// CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH.
[[nodiscard]] std::string_view arrow_field_format(ArrowFieldMetadataSpec const&,
                                                  bool published,
                                                  std::array<char, 32>& storage);

struct ArrowMetadataRange final {
  std::size_t offset{};
  std::size_t size{};
};

// Prepared replacement metadata for one trusted libcudf ArrowSchema root.
// Every child carries the field and column identities; a Numeric child also
// carries spatial-cudf.logical-type=numeric, an EWKB geometry child
// spatial-cudf.geometry-encoding=ewkb (plus geoarrow.wkb with crs:null when
// its CRS is unknown and it publishes SRID 0; a published SRID stays in its
// records), an ISO WKB geometry child the geoarrow.wkb extension type, and a
// GeoArrow geometry child its geoarrow.<type> extension and the nested
// GeoArrow children (make_geoarrow_schema_children). The ISO WKB and GeoArrow
// extensions' metadata is {"crs":"<srid>","crs_type":"srid"} for a field
// with an SRID, else {}. Validation and all allocation happen before
// commit(). commit() only writes the canonical root flag plus child flags,
// formats, metadata and children pointers and cannot fail. restore() must
// run before invoking libcudf's original schema release callback; it
// releases the GeoArrow children a consumer left in place.
class ArrowSchemaMetadataPatch final {
 public:
  ArrowSchemaMetadataPatch(std::pmr::memory_resource*,
                           std::span<ArrowFieldMetadataSpec const>);
  ArrowSchemaMetadataPatch(ArrowSchemaMetadataPatch const&) = delete;
  ArrowSchemaMetadataPatch& operator=(ArrowSchemaMetadataPatch const&) = delete;
  ArrowSchemaMetadataPatch(ArrowSchemaMetadataPatch&&) = delete;
  ArrowSchemaMetadataPatch& operator=(ArrowSchemaMetadataPatch&&) = delete;
  ~ArrowSchemaMetadataPatch();

  void validate_and_capture(ArrowSchema&);
  [[nodiscard]] bool commit() noexcept;
  void restore() noexcept;

  [[nodiscard]] bool prepared() const noexcept { return prepared_; }
  [[nodiscard]] bool committed() const noexcept { return committed_; }
  [[nodiscard]] std::span<char const> metadata(std::size_t) const noexcept;
  [[nodiscard]] std::size_t size() const noexcept { return fields_.size(); }

 private:
  struct CapturedChild final {
    ArrowSchema* schema{};
    char const* original_metadata{};
    char const* original_format{};
    std::int64_t original_flags{};
    // A GeoArrow field's nested children, published by commit().
    ArrowSchema* geoarrow_children[4]{};
    std::uint32_t geoarrow_count{};
  };
  void release_geoarrow_children() noexcept;

  std::pmr::vector<ArrowFieldMetadataSpec> fields_;
  std::pmr::vector<char> formats_;
  std::pmr::vector<ArrowMetadataRange> format_ranges_;
  std::pmr::vector<std::uint8_t> names_;
  std::pmr::vector<ArrowMetadataRange> name_ranges_;
  std::pmr::vector<char> metadata_;
  std::pmr::vector<ArrowMetadataRange> metadata_ranges_;
  std::pmr::vector<CapturedChild> captured_;
  ArrowSchema* root_{};
  std::int64_t original_root_flags_{};
  bool prepared_{};
  bool committed_{};
};

// The metadata blob of a field carrying only its type-dependent entries,
// the ones the export writes after a field's identities (for a
// GEOMETRY_GEOARROW field, ARROW:extension:name geoarrow.<type> and
// ARROW:extension:metadata as ArrowSchemaMetadataPatch writes it), allocated
// from `resource`.
[[nodiscard]] std::pmr::vector<char> arrow_type_metadata(std::pmr::memory_resource* resource,
                                                         ArrowFieldMetadataSpec const& field);

// Exact peak export envelope for libcudf's table-view conversion of `fields`
// after applying the local BOOL temporary-resource patch. Fixed-width,
// decimal, temporal and offsets buffers are borrowed, and a GeoArrow field's
// placeholder has none. Each nonempty BOOL output owns one padded Arrow
// bitmap, and one size_type count scalar is live temporarily during
// conversion; each zero-row offsets column owns one Int64 offset; each
// nonempty Decimal the export widens (arrow_decimal_bytes above its stored
// width) owns 16 bytes per row.
[[nodiscard]] std::uint64_t arrow_device_export_bytes(
    std::uint64_t rows, std::span<ArrowFieldMetadataSpec const> fields);

}
