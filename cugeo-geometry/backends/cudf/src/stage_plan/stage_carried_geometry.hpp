// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Deduplicate by lineage id, not geometry equality; storage must scale with retained rows.

#include "stage_plan/stage_values.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// `input` (rows kept by breaker relation `relation`, whose fields are its
// columns) with every streamed, non-constant geometry column the breaker must
// keep (StagePlan::kept_field_live) carried, so it survives the chunk. A
// carried column holding more rows than the frame uses (after a TOP_K merge)
// is re-carried over the frame's rows, column and membership error names
// keep only what the frame's rows name (compact_row_errors), and a rejection
// only the ids of the frame's rows (compact_rejections).
// `relation == kNone` keeps every column of a transient expression frame.
[[nodiscard]] Frame carry_geometry(Env& env, Frame const& input, std::size_t relation);

// One part of a geometry column a breaker concatenates: its frame (with
// rows) and its column.
struct GeometryPart final {
  Frame const* frame{};
  GeometryColumn const* geometry{};
};

// One carried geometry holding the rows of every part, for a breaker merging
// parts whose geometry columns differ. Each part is carried, a resident
// (non-streamed) geometry, or a LEFT join's null-extended NULL constant, whose
// rows become NULL rows; every other part shares one lineage slot. Parts of
// one layout merge in it; parts of the Point and region layouts merge in the
// region layout, each Point row becoming the region row of its Point as
// CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT states (geometry_operations.h): a NONEMPTY Point
// whose X and Y are NaN becomes an EMPTY row, and a Point with one NaN or an
// infinite X or Y makes the SDK refuse the merge with CUGEO_GEOMETRY_CUDA_UNSUPPORTED. The
// result's kind and families are the merged geometry's (cugeo_geometry_cuda_geometry_info).
// NotExecutable when a part is unavailable or a non-NULL constant.
[[nodiscard]] GeometryColumn merge_geometry(Env& env, std::vector<GeometryPart> const& parts);

// Relation row i is geometry row i, and the relation covers every geometry
// row (never for PAIRS lineage or carried Points).
[[nodiscard]] bool covers_geometry(Frame const& relation, GeometryColumn const& geometry) noexcept;

// `geometry` (a non-constant geometry column of `relation`) gathered by
// position: row i of the result is relation row i. For a kernel that needs
// its operand rows dense (a filtered or reordered frame). The rows are owned;
// the identity is a fresh one derived from the source's.
struct PositionalGeometry final {
  CarriedGeometry::Owned geometry;
  cugeo_geometry_cuda_geometry_identity identity{};
};
[[nodiscard]] PositionalGeometry gather_positional(Env& env, Frame const& relation,
                                                   GeometryColumn const& geometry);

// Geometry rows `rows` (UINT64, ordered on env.stream; repeats allowed) of
// `source`, in order, as one owned geometry with identity `identity`. Rows,
// row states and dimensions are copied exactly; CugeoGeometryCuda validates every
// row id against the source's extent.
[[nodiscard]] CarriedGeometry::Owned gather_geometry_rows(Env& env, cugeo_geometry_cuda_geometry* source,
                                                          ::cudf::column_view rows,
                                                          cugeo_geometry_cuda_geometry_identity const& identity);

// Row rows[i] of sources[source_of[i]] (of sources[0] when `source_of` is
// null), in order with repeats, as one owned geometry with identity
// `identity`: `rows` is UINT64 and `source_of` UINT32, ordered on env.stream,
// and the row CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW is a NULL row. Any WKB source selects
// lossless WKB for every row: non-NULL rows keep coordinate bits, states,
// families, dimensions and EMPTY members; NULL rows have no payload, family 0
// and XY dimensions. Otherwise the output has the layout the sources share,
// each row copied exactly, or with `region_layout` the
// region layout whatever their layouts, as CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT states
// (geometry_operations.h): a region row is copied exactly; a Point row becomes
// the region row of its Point, EMPTY when its X and Y are NaN; a NULL row of
// a Point-layout source is XY with the family a decode of the output gives a
// NULL row; and a Point with one NaN or an infinite X or Y makes the SDK
// refuse the call with CUGEO_GEOMETRY_CUDA_UNSUPPORTED. CugeoGeometryCuda validates every row and
// source index; `identity` carries their common label or per-value mode.
[[nodiscard]] CarriedGeometry::Owned gather_geometry_rows(
    Env& env, std::vector<cugeo_geometry_cuda_geometry*> const& sources, ::cudf::column_view rows,
    ::cudf::column_view const* source_of, cugeo_geometry_cuda_geometry_identity const& identity,
    bool region_layout);

// Geometry rows `rows` (UINT64, ordered on env.stream; repeats allowed) of
// `source`, either layout, in order, as one owned Point-layout geometry with
// identity `identity` (CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT): a Point row keeps its
// exact coordinates, state and dimension, a NULL row stays NULL. nullopt when
// a selected row is neither NULL nor a Point; the SDK reads every row's
// family on the device and the call reads one status block back.
[[nodiscard]] std::optional<CarriedGeometry::Owned> gather_point_rows(
    Env& env, cugeo_geometry_cuda_geometry* source, ::cudf::column_view rows,
    cugeo_geometry_cuda_geometry_identity const& identity);

// The validated identity and label mode of carried or SDK-owned geometry.
[[nodiscard]] cugeo_geometry_cuda_geometry_identity geometry_identity(Env& env, GeometryColumn const& geometry);

// Fresh output identity preserving a source's per-value mode. Uniform-only
// sources of different labels are held per value when `unconstrained_labels`
// (GeometryColumn::unconstrained_labels of a gathered column), else
// CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE names uniform_refusal. Preserves the supplied version
// and validity evidence.
[[nodiscard]] cugeo_geometry_cuda_geometry_identity gathered_identity(
    Env&,std::vector<cugeo_geometry_cuda_geometry*> const&,cugeo_geometry_cuda_geometry_identity,char const* uniform_refusal,
    bool unconstrained_labels);
// The uniform SRID of `geometry`, 0 for a per-value identity or NULL constant.
[[nodiscard]] std::int32_t geometry_srid(Env& env, GeometryColumn const& geometry);

// The one SRID the non-NULL rows of a geometry column's sources carry: the
// chunks of a uniform streamed column or the batches of a result stream.
// A source with no non-NULL row
// carries no SRID and agrees with any, so the answer is the same however the
// rows are split into sources.
class SridAgreement final {
 public:
  // Folds a source labelled `srid` (geometry_srid). `has_row()` tells whether
  // the source holds a non-NULL row; it runs only when `srid` differs from
  // the SRID agreed so far, so sources of one SRID ask it at most once.
  // Returns whether the source carries the agreed SRID; false when it holds
  // only NULL rows. Raises CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE ("stage program not
  // executable at run time: " then `refusal`) when its rows carry another.
  template <class HasRow>
  bool fold(std::int32_t srid, HasRow&& has_row, char const* refusal) {
    if (srid_ == srid) return true;
    if (!has_row()) return false;
    if (srid_.has_value()) refuse(refusal);
    srid_ = srid;
    return true;
  }
  // Folds the rows of `geometry`, a column of `relation`, for a result field
  // whose rows decide its SRID (result_srid_from_rows), with cugeo_geometry_cudf
  // srid_source `srid_source`. An ISO WKB or GeoArrow field
  // (CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS) folds per-value rows by the one label they carry
  // (geometry_labels) and refuses several; an EWKB field's rows keep their
  // own labels, so its per-value geometry folds as SRID 0.
  bool fold(Env& env, Frame const& relation, GeometryColumn const& geometry,
            std::uint32_t srid_source, char const* refusal);
  // The agreed SRID; none while no source has carried one.
  [[nodiscard]] std::optional<std::int32_t> srid() const noexcept { return srid_; }

 private:
  [[noreturn]] static void refuse(char const* refusal);
  std::optional<std::int32_t> srid_;
};

// The SRID a whole result publishes for such a field: the one a fresh
// SridAgreement folds from `relation`, 0 when no row carries one. A uniform
// SRID 0, and an EWKB field's per-value rows, read no rows.
[[nodiscard]] std::int32_t published_row_srid(Env& env, Frame const& relation,
                                              GeometryColumn const& geometry,
                                              std::uint32_t srid_source, char const* refusal);

// Whether `geometry` holds a non-NULL row: among `rows` (UINT64 geometry
// rows, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW for none) when given, else among all its rows.
// False for a NULL constant. One device reduction and a host read.
[[nodiscard]] bool has_geometry_row(Env& env, GeometryColumn const& geometry,
                                    ::cudf::column_view const* rows = nullptr);

// Whether a row of `relation` holds a non-NULL row of `geometry`, a column of
// `relation`. One device reduction and a host read.
[[nodiscard]] bool has_geometry_row(Env& env, Frame const& relation,
                                    GeometryColumn const& geometry);

// A fresh identity (with the source's SRID) for rows gathered or derived from
// `geometry`'s.
[[nodiscard]] cugeo_geometry_cuda_geometry_identity derived_identity(Env& env,
                                                       GeometryColumn const& geometry);

// Makes every positional geometry column of `frame` (rows evaluated over the
// frame's own rows: GeometryColumn::positional) ordinary carried geometry:
// its ids become a new lineage slot of the frame, so a later filter, sort,
// join or breaker keeps them aligned as it keeps any lineage. For a frame
// built from expressions evaluated over a relation with the same rows in
// the same order (a Project). A NULL constant carrying fresh ids
// (pending_null_ids) adds its ids the same way.
void keep_positional(Frame& frame);

// Whether `geometry` is a NULL constant whose `carried` holds fresh ids and
// no geometry, not yet kept by a frame (GeometryColumn::positional).
[[nodiscard]] bool pending_null_ids(GeometryColumn const& geometry) noexcept;

// A relation holding only owned (or scalar) storage: safe to keep after the
// chunk it came from is released. Live streamed geometry is carried
// (carry_geometry); a dead geometry column becomes unavailable (evaluating it
// later fails closed). `relation == kNone` owns every column, including the
// right-side fields of a SEMI/ANTI join's predicate frame.
[[nodiscard]] Frame own_relation(Env& env, Frame const& input, std::size_t relation);

}
