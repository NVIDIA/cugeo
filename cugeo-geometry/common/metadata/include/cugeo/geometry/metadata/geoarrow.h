// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cugeo/geometry/metadata/geoparquet.h>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
namespace cugeo::geometry::metadata {
// The facts of one GeoArrow `ARROW:extension:metadata` value, stated in the
// GeoParquet terms of Column: crs is Null (unknown) when the member is
// omitted or null, since GeoArrow has no default CRS; Object with crs_json
// the member's JSON text for a PROJJSON object; Other with crs_json the
// member's JSON text for any other value (a string such as "EPSG:4326" keeps
// its quotes). crs_type is the decoded `crs_type` string, empty when absent.
// edges is Planar when omitted, Spherical for "spherical" and Other for any
// other value (the ellipsoidal algorithms included). edges_declared
// distinguishes an explicit member from the planar default.
struct GeoArrowField {
  Crs crs=Crs::Null;
  std::string crs_json, crs_type;
  Edges edges=Edges::Planar;
  bool edges_declared=false;
};
// Parses one extension metadata value. Empty input is the empty object.
// Malformed JSON, a value that is not an object, a duplicate member and a
// non-string crs_type are Error. Limits as parseGeoParquet: 4 MiB and 64
// nested containers.
GeoArrowField parseGeoArrowMetadata(std::string_view);
// The EPSG code a declared CRS names, or nullopt when it names none this
// recognizes: a PROJJSON object whose root `id` has authority "EPSG"
// (ASCII case-insensitive) and a positive int32 code, written as a JSON
// integer or a string of digits, or a JSON string "EPSG:<code>" with the
// same bounds. Omitted, Null and every other CRS name no code. Never throws
// for crs_json of a parsed Column or GeoArrowField.
std::optional<std::int32_t> epsgCode(Crs, std::string_view crs_json);
// The catalog SRID a GeoArrow field names, or nullopt when it names none:
// crs_type "srid" with crs a JSON string of decimal digits whose value is a
// positive int32 (GeoArrow's opaque identifier into the producer's
// spatial_ref_sys). A CRS object instead names the captured catalog's stored
// SRID when its root id has authority EPSG or ESRI (ASCII case-insensitive)
// and a positive int32 code (JSON integer or digit string), independently
// of crs_type. Other objects, absent catalog pairs and other forms name none.
// Raw CRS JSON is unchanged. Never throws for a parsed GeoArrowField.
std::optional<std::int32_t> postgisSrid(GeoArrowField const&);
// The captured stored SRID of a GeoParquet column's root EPSG/ESRI object id,
// under the same object rule as the GeoArrow overload. Omitted (CRS84), Null
// and Other name none. Never throws for a parsed Column; raw JSON is unchanged.
std::optional<std::int32_t> postgisSrid(Column const&);
// The authority label of a stored SRID in the same captured catalog used by
// postgisSrid, or nullopt when the row has no authority pair. This is a catalog
// lookup, not identification of an arbitrary CRS definition.
struct SridAuthority { std::string_view authority; std::int32_t code; };
std::optional<SridAuthority> postgisAuthority(std::int32_t srid) noexcept;
} // namespace cugeo::geometry::metadata
