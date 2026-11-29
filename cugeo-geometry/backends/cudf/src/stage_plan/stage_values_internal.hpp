// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_extract_field.hpp"
#include "cuda_failure.hpp"
#include "provider_lifecycle.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/column/column.hpp>
#include <cudf/scalar/scalar.hpp>

#include <cuda_runtime_api.h>
#include <cugeo/geometry/cuda/cuda_interop/wkb.h>
#include <cugeo/geometry/cuda/cuda_interop/geometry_operations.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage::values_internal {

// ST_SRID per relation row, NULL exactly where geometry is NULL.
[[nodiscard]] Column geometry_srids(Env& env, Frame const& relation,
                                      GeometryColumn const& geometry);

// geometry_srids of a column operand with per-value labels, before NULL rows
// are masked: per relation row its label (INT32, 0 under NULL, no NULLs) and
// whether it is non-NULL (BOOL8, no NULLs). It builds no null mask and no
// scalar, so it waits on no host read. `storage` still borrows the geometry's
// storage, which reads queued on env.stream copy from: release it after a host
// read has completed env.stream, and its release waits on nothing.
struct SridRows final {
  Column labels;
  Column present;
  ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> storage;
};
[[nodiscard]] SridRows per_value_srid_rows(Env& env, Frame const& relation,
                                           GeometryColumn const& geometry);

// Explicit Intersects maps allow distinct operand frames. Other pairwise calls
// use the same frame for both operands.
Column pairwise_predicate(Env& env, Call call, GeometryColumn const& left,
                          GeometryColumn const& right, std::optional<double> radius,
                          Frame const& relation, Frame const& right_relation,
                          std::optional<std::array<::cudf::column_view, 2>> maps = std::nullopt);

// A child pass may already have committed work. Its failure must bypass a
// waiting parent's rollback-safe resource retries and retain its own status.
struct DemandFailure final {
  std::exception_ptr cause;
};

using ColumnPtr = std::shared_ptr<::cudf::column>;

[[noreturn]] void not_executable(std::string_view reason);
void require(cugeo_geometry_cudf_status status, char const* subject);
// The message of CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED for a PostgreSQL timestamp past
// signed 64-bit Unix microseconds.
inline constexpr char const* kPastMicrosecondsMessage =
    "timestamp past 294247-01-10 04:00:54.775807 has no 64-bit Unix microseconds";
// Raises for a word of date_trunc_calendar::TimestampFault bits, if any:
// `status` with PostgreSQL's `out_of_range` message when a row is outside
// PostgreSQL's range, else CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED when a row is a
// PostgreSQL timestamp past signed 64-bit Unix microseconds (PostgreSQL
// answers).
void raise_timestamp_faults(std::uint32_t faults, char const* out_of_range,
                            cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE);
// `compute()`, a row-invariant value of a frame of `rows` rows. In row-error
// mode a row error it raises marks every row and yields a NULL scalar of
// `type`; outside it, or for any other failure, it raises.
Column scalar_row_errors(Env& env, ::cudf::size_type rows, ::cudf::data_type type,
                         std::function<Column()> const& compute);
Column value_column(std::unique_ptr<::cudf::column> column);
Column scalar_column(std::unique_ptr<::cudf::scalar> scalar);
::cudf::column_view zero_offset(Env& env, ::cudf::column_view view,
                              std::shared_ptr<::cudf::column>& keep);
// `rows` NULL rows of `type` on env.stream; a fixed-width payload is zero.
std::unique_ptr<::cudf::column> all_null_column(Env& env, ::cudf::data_type type,
                                              ::cudf::size_type rows);

// stage_values_geometry.cpp
// True when the relation's rows are exactly the geometry's rows, in order.
bool geometry_dense(Frame const& relation, GeometryColumn const& geometry);
Column align_to_relation(Env& env, Frame const& relation,
                         GeometryColumn const& geometry,
                         std::unique_ptr<::cudf::column> per_geometry_row);
std::unique_ptr<::cudf::column> present_rows(Env& env, GeometryColumn const& geometry);
// Per row of `relation`: TRUE where its `geometry` row is not SQL NULL (BOOL8,
// no NULLs); a constant's presence is broadcast to every row. Reads the row
// states of the relation's rows only.
std::unique_ptr<::cudf::column> present_relation_rows(Env& env, Frame const& relation,
                                                    GeometryColumn const& geometry);
// Per geometry row: TRUE for a nonempty row (BOOL8, no NULLs).
std::unique_ptr<::cudf::column> nonempty_rows(Env& env, GeometryColumn const& geometry);
// Per geometry row: TRUE for a SQL NULL or EMPTY row (BOOL8, no NULLs).
std::unique_ptr<::cudf::column> absent_rows(Env& env, GeometryColumn const& geometry);
// The null mask of the rows where `valid` (BOOL8) is false, its allocation
// tail zeroed, and its NULL count. `valid_rows`, when the caller knows how
// many rows of `valid` are TRUE, spares the host read of that count.
std::pair<rmm::device_buffer, ::cudf::size_type> validity_mask(
    Env& env, ::cudf::column_view valid, std::optional<::cudf::size_type> valid_rows = std::nullopt);
// `values` with the rows where `valid` (BOOL8) is false set NULL; with
// `valid_rows` as validity_mask, and no mask when every row is valid.
std::unique_ptr<::cudf::column> bool_column_with_validity(
    Env& env, std::unique_ptr<::cudf::column> values, ::cudf::column_view valid,
    std::optional<::cudf::size_type> valid_rows = std::nullopt);
// Per geometry row: TRUE for an EMPTY row, FALSE for a nonempty one, NULL for
// a SQL NULL row.
std::unique_ptr<::cudf::column> empty_rows(Env& env, GeometryColumn const& geometry);
// A per-row Boolean for a spatial predicate between a per-row and a constant
// geometry (or two per-row geometries). With `capture`, an ST_DWithin whose
// point metric scan runs stores each row's distance there
// (Env::DistanceCapture).
Column spatial_predicate(Env& env, Call call, Column const& left, Column const& right,
                         std::optional<double> radius, Frame const& relation,
                         Env::DistanceCapture* capture = nullptr);
// ST_Equals of two geometry operands (at most one constant) over
// `relation`'s rows: TRUE where they are identical (identical_rows), where
// each covers the other (ST_Covers in both orders, PostGIS's T*F**FFF*
// point-set equality) or where both are EMPTY, of any families; FALSE where
// one is EMPTY; NULL where either is NULL. Differing
// SRIDs throw CUGEO_GEOMETRY_CUDF_MIXED_SRID for the whole call, EMPTY operands included
// (spatial_value_errors names the rows). The operands' families are those
// ST_Covers reads.
Column spatial_equals(Env& env, Column const& left, Column const& right, Frame const& relation);
// NULL suppresses spatial value errors; ST_Covers also answers EMPTY before checking SRIDs.
[[nodiscard]] constexpr bool value_error_skips_empty(Call call) noexcept {
  return call == Call::kCovers;
}
// SQL-order operands raise only on demanded incompatible present pairs, or
// present pairs with a negative radius. After a mixed-SRID error, the other
// rows of a per-value operand inside extra_valid still evaluate; absent(valid)
// supplies strict NULL/EMPTY results and placeholders. extra_valid, when set,
// also guards errors and validity (a nullable radius). `geography`: the call
// reads its operands as geography, so it names the geography function in a
// mixed-SRID error and compares SRIDs through geographic_srid. A per-value
// operand's pairs of SRIDs that differ so raise after the call returns.
Column spatial_value_errors(Env& env, Call call, bool geography, GeometryColumn const& first,
                            GeometryColumn const& second, Frame const& relation,
                            std::function<Column(Frame const&, GeometryColumn const&, GeometryColumn const&)> const& evaluate,
                            std::function<Column(::cudf::column_view valid)> const& absent,
                            std::optional<::cudf::column_view> extra_valid = std::nullopt);
// `absent` of spatial_value_errors for a call whose value is `type` (BOOL8 or
// FLOAT64): FALSE or 0 where `valid`, NULL elsewhere.
Column strict_placeholder(Env& env, ::cudf::data_type type, ::cudf::column_view valid);
// The BOOL8 column, with its NULLs, of a CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS result of
// `rows` rows.
std::unique_ptr<::cudf::column> boolean_result(Env& env, cugeo_geometry_cuda_result* result, std::uint64_t rows);
// Counts one per-pair SDK call of `pairs` pairs in Env::pair_predicates.
void count_pair_predicate(Env& env, std::uint64_t pairs, cugeo_geometry_cuda_stats const& stats);
// stage_region_predicates.cpp: a topology predicate between a per-row operand
// and a constant, each a Point column or region-layout rows (`constant_first`:
// the constant is the left operand).
Column region_constant_predicate(Env& env, Call call, GeometryColumn const& rows,
                                 GeometryColumn const& constant, bool constant_first,
                                 Frame const& relation);
// stage_region_predicates.cpp: a topology predicate between two per-row
// operands, pair by pair over `relation`'s rows in SQL operand order, each a
// Point column or region-layout rows; NULL where either row is NULL.
Column region_pairs_predicate(Env& env, Call call, GeometryColumn const& left,
                              GeometryColumn const& right, Frame const& relation,
                              std::optional<std::array<::cudf::column_view, 2>> maps = std::nullopt);
Column spatial_distance(Env& env, Column const& left, Column const& right,
                        Frame const& relation);
// Frame-aligned initialized FLOAT64 values and non-null BOOL8 presence.
// Presence may exclude marked errors independently of original input NULLs.
struct DistanceRadii final {
  ::cudf::column_view values;
  ::cudf::column_view valid;
};
// stage_distance_pairs.cpp: exact ST_Distance (CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE)
// or ST_DWithin (CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN, `radius` or `radii` set) of operands of
// any family, each per-row or constant, pair by pair over `relation`'s rows
// in SQL operand order, in one SDK call whose result validity comes back with
// its control. `stats`, when set, receives the SDK call's cugeo_geometry_cuda_stats (left
// untouched when no call is made). `modes` (BOOL8, one per row, only with
// distance_mode CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR) measures each row on the
// spheroid where TRUE and the sphere where FALSE; a NULL mode, or a radius
// absent from `radii`, makes the row NULL without evaluating it.
Column distance_pairs(Env& env, std::uint32_t operation, GeometryColumn const& left,
                      GeometryColumn const& right, std::optional<double> radius,
                      Frame const& relation, cugeo_geometry_cuda_stats* stats = nullptr,
                      std::optional<DistanceRadii> radii = std::nullopt,
                      std::uint32_t distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR,
                      ::cudf::column_view const* modes = nullptr);
// `radii` (FLOAT64, relation-aligned) as DistanceRadii: NULL rows read 0 and
// are absent. `keep` owns the columns the result views.
DistanceRadii distance_radii(Env& env, ::cudf::column_view radii,
                             std::vector<std::unique_ptr<::cudf::column>>& keep);
// Nullable radii and both geometry operands are aligned to relation's rows.
Column dwithin_radius_column(Env& env, Column const& left, Column const& right,
                             ::cudf::column_view radii, Frame const& relation);
// Maps a predicate's relation rows to UINT64 geometry rows, repeating a constant row
// or resolving a paired Read through its retained occurrence map.
// Only frame occurrence IDs, bounded by INT32_MAX at admission, are narrowed.
std::unique_ptr<::cudf::column> paired_rows(Env&, Frame const&, GeometryColumn const&);
[[noreturn]] void throw_paired_spatial_failure(
    cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic, GeometryColumn const& left,
    GeometryColumn const& right, char const* fallback, char const* occurrence_fallback = nullptr);

Column to_geography(Env& env, Expr const& expression, Frame const& relation);
// The geometry row (UINT64) of every relation row for a per-row operand: the
// device row map of a per-pair SDK request, on env.stream.
std::unique_ptr<::cudf::column> device_rows(Env& env, Frame const& relation,
                                          GeometryColumn const& geometry);
Column point_coordinate(Env& env, Column const& argument, Frame const& relation,
                        bool x);

// One nullable SDK measure per geometry row; rows excluded by relation
// are NULL. Allocates on env.stream from env.mr, including the validity mask.
std::unique_ptr<::cudf::column> measure_rows(Env& env, Frame const& relation,
                                          GeometryColumn const& geometry, std::uint32_t measure);

// stage_geometry_functions.cpp: ST_Area of one geometry, ST_NPoints, the box
// ordinates, GeometryType / ST_GeometryType and ST_SRID (measures),
// ST_Centroid / ST_Envelope / ST_Buffer (derived geometry columns) and
// ST_AsBinary / ST_AsEWKB (bytea per relation row; the byte order operand is
// a Text literal).
Column geometry_measure(Env& env, Expr const& expression, Frame const& relation);
Column derived_geometry(Env& env, Expr const& expression, Frame const& relation);
Column constructed_geometry(Env& env, Expr const& expression, Frame const& relation);
Column geometry_wkb(Env& env, Expr const& expression, Frame const& relation);
// Per row of `relation`: TRUE where `left` and `right` (at most one
// constant) are the same geometry, as PostGIS's ST_Equals compares its
// serialized operands: equal EWKB (type, axes, SRID and every ordinate bit
// for bit), and no NaN ordinate, which fails PostGIS's box test first.
// NULL where either is NULL.
std::unique_ptr<::cudf::column> identical_rows(Env& env, GeometryColumn const& left,
                                             GeometryColumn const& right, Frame const& relation);
// ST_MakeValid of one geometry, row for row (CUGEO_GEOMETRY_CUDA_WKB storage).
Column repaired_geometry(Env& env, Expr const& expression, Frame const& relation);
Column geometry_text(Env& env, Expr const& expression, Frame const& relation);
// Row-error mode only: marks each row of `relation` whose `geometry` row is
// TRUE in `per_row` (BOOL8, one per row of the geometry's handle; a
// constant's constant_row decides every row) in env.row_errors.
void mark_geometry_rows(Env& env, Frame const& relation, GeometryColumn const& geometry,
                        std::unique_ptr<::cudf::column> per_row);
// stage_transform.cpp: ST_Transform to a literal target SRID, a geometry
// aligned exactly as its operand.
Column transform_geometry(Env& env, Expr const& expression, Frame const& relation);
// Constructs Point-pair LineStrings or overlays two geometries. An overlay
// retains line/point components in WKB; with contacts, it returns only
// polygonal parts plus UINT8 flags for rows that also contain lines or points.
Column geometry_pair(Env& env, Expr const& expression, Frame const& relation,
                        std::unique_ptr<::cudf::column>* contacts = nullptr);
// Whether `expression` is an overlay call.
bool overlay_call(Expr const& expression);
// ST_Area(ST_Intersection(a, b)) (Expr::overlap_area): the area of each row's
// overlap, without writing the intersection.
Column overlap_area(Env& env, Expr const& area, Frame const& relation);
Column set_srid_geometry(Env& env, Expr const& expression, Frame const& relation);

// stage_extract.cu: extract (NUMERIC) and date_part (FLOAT64) of a timestamp.
Column extract(Env& env, Expr const& expression, Frame const& relation);
// `field` of each row of `timestamps` (TIMESTAMP_MILLISECONDS or
// TIMESTAMP_MICROSECONDS, any view offset): NUMERIC text when `numeric`,
// else FLOAT64, NULL where the input is NULL. A NULL row's payload is not
// read. Synchronizes `stream`; throws StatusError(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE)
// for a non-NULL millisecond value outside PostgreSQL's timestamp range, or
// with `row_errors` (row-error mode, one byte per row) sets that row's byte
// instead; CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED for one PostgreSQL holds past the
// microsecond range.
std::unique_ptr<::cudf::column> extract_column(ExtractField field, bool numeric,
                                             ::cudf::column_view timestamps,
                                             std::uint8_t* row_errors, ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr);

// stage_values_scalar.cpp
Column comparison(Env& env, Expr const& expression, Frame const& relation);
// GREATEST / LEAST: NULL operands skipped, NULL only where every operand is,
// the earliest of equal operands kept with its own value (a NUMERIC's
// display scale, a Float64's sign of zero).
Column min_max(Env& env, Expr const& expression, Frame const& relation);
Column logical(Env& env, Expr const& expression, Frame const& relation);
Column is_null(Env& env, Expr const& expression, Frame const& relation);
Column is_empty(Env& env, Expr const& expression, Frame const& relation);

// stage_wkb_emptiness.cpp: ST_IsEmpty over a raw WKB value (a STRING column
// or a NULL scalar), read from the record headers without a decode.
Column wkb_is_empty(Env& env, Column const& wkb, Frame const& relation, Expr const& decode);
Column decode_wkb(Env& env, Column const& wkb, Frame const& relation, Expr const& decode);
void check_wkb_source_declaration(Env&, Column const&, Frame const&, cugeo_geometry_cuda_cuda_wkb_decode_report const&);
Column date_trunc(Env& env, Expr const& expression, Frame const& relation);
Column subtract_timestamp(Env& env, Expr const& expression, Frame const& relation);

// stage_calendar.cu: Date widening and day arithmetic.
Column calendar(Env& env, Expr const& expression, Frame const& relation);
Column to_float64(Env& env, Expr const& expression, Frame const& relation);
std::optional<double> literal_radius(Env& env, std::size_t expression);
// The host value of a literal or execution parameter `expression`, as the
// plan or parameter inventory carries it; nullopt for any other expression.
struct HostConstant final {
  bool valid{};
  std::uint64_t bits{};
};
std::optional<HostConstant> host_constant(Env& env, std::size_t expression);

}
