// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: reader-independent declared GeoParquet geometry facts and the dataset
// declarations of footer `geo` and `pandas` metadata.
// Does not own: file acquisition, physical columns, validity or spatial meaning.
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace cugeo::geometry::metadata {
enum Family : uint32_t {
  Point=1u<<0, LineString=1u<<1, Polygon=1u<<2, MultiPoint=1u<<3,
  MultiLineString=1u<<4, MultiPolygon=1u<<5, GeometryCollection=1u<<6
};
enum class Axes : uint32_t { XY=1, XYZ=2, XYM=3, XYZM=4 };
enum class Crs : uint32_t { Omitted=1, Null=2, Object=3, Other=4 };
enum class Edges : uint32_t { Planar=1, Spherical=2, Other=3 };
struct Column {
  std::string name, encoding="WKB", crs_json;
  uint32_t family_mask=0; // Unknown/empty declarations prove no narrower family.
  Axes axes=Axes::XY;
  Crs crs=Crs::Omitted;
  Edges edges=Edges::Planar;
  bool primary=false;
  std::vector<std::vector<std::string>> bbox_leaves;
};
class Error : public std::runtime_error {
 public: using std::runtime_error::runtime_error;
};
// Parses footer metadata only. It neither inspects a payload nor proves valid
// geometry. Malformed optional covering shapes disable the optimization hint;
// malformed JSON is an error. Limits: 4 MiB, 64 nested containers, 4096 columns.
std::vector<Column> parseGeoParquet(std::string_view);
// The declaration a `geo` value makes for every file of a dataset, as canonical
// JSON text: object members sorted by key (members with equal keys keep their
// order), strings re-escaped, numbers and literals as written, arrays in
// order, no whitespace, and without the `bbox` member of each column, which
// describes only its own file (GeoParquet 1.1). Files whose declarations are
// equal declare the same columns, encodings, families, axes, CRS, edges,
// coverings and every other member. Accepts, rejects and bounds its input
// exactly as parseGeoParquet, throwing Error where it throws; empty input
// returns an empty declaration.
std::string datasetDeclaration(std::string_view);
// The declaration a pyarrow `pandas` schema-metadata value makes for every file
// of a dataset: its canonical JSON text as datasetDeclaration writes it, without
// the `start`, `stop` and `step` of each RangeIndex descriptor (an object of the
// root `index_columns` array whose `kind` is "range"), which describe only its
// own file's rows. Column entries, index names and every other index are
// declared for the dataset. Throws Error for input that is not one JSON value,
// exceeds 4 MiB or nests more than 63 containers, or holds an `index_columns`
// object naming its `kind` more than once or a range descriptor without exactly
// one integer `start`, `stop` and `step`, or with a zero `step`.
std::string pandasDatasetDeclaration(std::string_view);
} // namespace cugeo::geometry::metadata
