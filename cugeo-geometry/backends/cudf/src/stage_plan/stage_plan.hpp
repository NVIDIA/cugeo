// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Typed, validated view of a stage program. Construction is pure CPU:
// it walks the descriptor once, builds the relation/expression graph, and runs
// the closed per-implementation validators of the stage contract
// (backends/cudf/contracts/README.md). Anything outside the contract
// throws StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) naming the stage, implementation,
// operation and reason; no device work is ever needed to reject a program.

#include "cugeo/geometry/cudf/api.h"
#include "logical_type_contract.hpp"
#include "stage_plan/stage_segments.hpp"
#include "stage_plan/stage_strategy.hpp"
#include "window_range_offset.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

inline constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

// A SQL value type as carried by value records and program fields.
struct ValueType final {
  std::uint32_t logical{};
  std::int32_t precision{};
  std::int32_t scale{};
  std::uint32_t unit{};
  std::uint32_t adjusted{};
  bool nullable{};

  [[nodiscard]] bool same_value(ValueType const& other) const noexcept {
    return logical == other.logical && precision == other.precision &&
           scale == other.scale && unit == other.unit &&
           adjusted == other.adjusted;
  }
  [[nodiscard]] bool operator==(ValueType const&) const noexcept = default;
};

enum class Call : std::uint8_t {
  kAnd,
  kOr,
  kNot,
  kIsNull,
  kIsEmpty,
  kEqual,
  // NULL-safe equality (IS NOT DISTINCT FROM): never NULL.
  kNotDistinct,
  kLessThan,
  kLessEqual,
  kInList,
  kDateTrunc,
  kSubtractTimestamp,
  // Calendar arithmetic over Date day counts (stage_calendar.cu).
  kToTimestamp,
  kAddDays,
  kSubtractDays,
  kSubtractDate,
  kToInt64,
  kToFloat64,
  kGeomFromWkb,
  kX,
  kY,
  kDistance,
  // ST_DistanceSphere of two Points (stage_point_pair_metric.hpp,
  // point_pair_sphere_distance), with an optional radius operand.
  kDistanceSphere,
  kIntersects,
  kContains,
  kWithin,
  kCovers,
  kCoveredBy,
  kTouches,
  // ST_Equals: ST_Covers in both operand orders, or two EMPTY operands.
  kEquals,
  kDWithin,
  // Per-row planar convex hull.
  kConvexHull,
  kArea,
  // Float64 add/subtract/divide, NULLIF and CASE (stage_arithmetic.hpp).
  kAdd,
  kSubtract,
  kDivide,
  kNullIf,
  kCaseWhen,
  // SQL COALESCE over any number of operands of one value type, always
  // evaluated lazily (stage_guarded_eval.hpp).
  kCoalesce,
  // MakeLine constructs an ordinary Point/Point LineString value.
  // ST_Length(ST_MakeLine(a, b)) runs the SDK point-pair metric over the
  // frame. ST_Length of any other geometry is a per-row geometry measure.
  kMakeLine,
  kLength,
  kPerimeter,
  // Per-row overlays of two geometries (stage_geometry_overlay.cpp); under
  // ST_Area the overlap is measured without writing it (Expr::overlap_area).
  kIntersection,
  // Exact arithmetic (stage_exact_arithmetic.hpp): int4/int8 and numeric
  // `+ - * / %` (a core:add, core:subtract or core:divide with an exact
  // overload, which the builder retags), int4/int8 to NUMERIC text and to
  // Decimal. kMultiply also serves Float64 (stage_arithmetic.hpp).
  kModulo,
  kExactDivide,
  kExactAdd,
  kExactSubtract,
  kMultiply,
  kToNumeric,
  kToDecimal,
  // Per-row geometry functions (stage_geometry_functions.hpp): measures of
  // one geometry and the geometries derived from it.
  kCentroid,
  kMakePoint,
  kMakeEnvelope,
  kEnvelope,
  kBoundary,
  kBuffer,
  kNPoints,
  kGeometryType,
  kStGeometryType,
  kXMin,
  kYMin,
  kXMax,
  kYMax,
  // Float64 program nodes: floor(float8), and float8 division by a divisor
  // not proven nonzero (raises division by zero, 22012).
  kFloor,
  kCheckedDivide,
  // extract / date_part over a timestamp (stage_extract.hpp).
  kExtract,
  kDatePart,
  kDifference,
  kUnion,
  kSymDifference,
  kTransform,
  kSetSrid,
  kToGeography,
  kCollectionExtract,
  kUnaryUnion,
  // ST_AsText and ST_AsEWKT (stage_geometry_functions.cpp evaluates them and
  // stage_geometry_output.cpp writes the text).
  kAsText,
  kAsEwkt,
  // The stored SRID and the WKB or EWKB bytes of a geometry
  // (stage_geometry_functions.cpp).
  kSrid,
  kAsBinary,
  kAsEwkb,
  // ST_MakeValid repairs one geometry per input row; its result is only
  // published (stage_geometry_functions.cpp).
  kMakeValid,
  // GREATEST / LEAST over operands of one value type: NULLs skipped, the
  // earliest of equal operands kept (a Float64 program node over Float64).
  kGreatest,
  kLeast,
  // An Int32 or Int64 as its PostgreSQL decimal text (int4out / int8out).
  kToText,
  // text || text and replace(text, text, text) (stage_text.cpp).
  kTextConcat,
  kReplace,
};

[[nodiscard]] bool is_topology_predicate(Call call) noexcept;
[[nodiscard]] bool is_spatial_predicate(Call call) noexcept;
// CUGEO_GEOMETRY_CUDA_INTERSECTS..CUGEO_GEOMETRY_CUDA_DWITHIN for a spatial predicate.
[[nodiscard]] std::uint32_t spatial_operation(Call call) noexcept;

// After record validation, check runtime-only call availability: a TRANSFORM
// call needs `transforms` (the image has a coordinate transformation executor
// and the context an SRID catalog), else CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. Structural
// stage errors precede a missing executor; CPU structural admission does not
// require an executor.
void check_runtime_capabilities(cugeo_geometry_cudf_program_desc const& descriptor, bool transforms);

enum class ExprKind : std::uint8_t { kField, kLiteral, kParameter, kCall };

struct Expr final {
  ExprKind kind{};
  Call call{};
  std::size_t op_index{};
  std::uint64_t occurrence{};
  ValueType type{};
  // kField: ordinal in the evaluation relation's output field list.
  std::size_t field_ordinal{kNone};
  // kCall: argument expression indices, Plan::arguments()[first, first+count).
  std::size_t first_argument{};
  std::size_t argument_count{};
  // The value is a broadcast constant: a literal, a SCALARIZE value, a field
  // of a constant join's zero-or-one side, or a call over constants only. A
  // field of any other zero-or-one relation (LIMIT 1, an Aggregate without
  // keys) is a per-row value of at most one row, not a constant.
  bool constant{};
  // The evaluation relation (Plan::relations() index).
  std::size_t relation{kNone};
  // kDistance that reads a KNN join's pair distance (Frame::distance): the
  // join relation. A VALUE demand term binds a later stage's call to the
  // join; inside the join's stage, a call over the join relation of the
  // join's two operands (either order) reads it too.
  std::size_t knn_join{kNone};
  // kDistance a VALUE term binds to a FILTER's ST_DWithin conjunct of the
  // same two operands, either order (Relation::distance_conjunct): the
  // FILTER relation. It reads Frame::distance where the frame carries that
  // FILTER's distance, and is evaluated where not.
  std::size_t dwithin_filter{kNone};
  // kLength of a kMakeLine, or kDistance between two per-row geometry
  // operands outside a KNN_JOIN, in a Project's items: the call's slot in
  // [0, StagePlan::point_pair_metrics()), shared by the Project's equal calls
  // (the same kind over the same operands in SQL order). A PROJECT measures
  // each slot once per input frame (stage_values.cpp).
  std::size_t point_pair_metric{kNone};
  // kArea of a kIntersection: the overlap's area, measured without writing
  // the intersection geometry.
  bool overlap_area{};
  bool wkb_explicit_srid{};
  std::int32_t wkb_srid{};
  bool wkb_keeps_axes{};
  bool wkb_collect_member{};
  bool wkb_preserve_axes{};
  bool wkb_names_m{};
  bool wkb_every_family_consumer{};
};

enum class RelKind : std::uint8_t {
  kUnit,
  kRead,
  kFilter,
  kProject,
  kJoin,
  kAggregate,
  kSort,
  kTopK,
  kLimit,
  kScalarize,
  kWindow,
  kResult,
};

struct SortKey final {
  std::size_t expression{};
  bool descending{};
  // SQL final position: true puts NULLs before every non-NULL row.
  bool nulls_first{};
};

enum class AggregateKind : std::uint8_t {
  kCountRows,
  kCountValid,
  kSum,
  kAverage,
  kMin,
  kMax,
  // ST_Collect retains member occurrences; a bounds-only consumer permits
  // the mergeable bounds strategy (stage_aggregate.hpp).
  kCollect,
  // ST_Union(geometry) of Polygon and MultiPolygon members (the generic
  // AGGREGATE keeps each group's members and unions them as it finishes).
  kUnion,
};

struct AggregateSpec final {
  AggregateKind kind{};
  std::size_t expression{kNone};
  ValueType argument{};
  ValueType result{};
  // AVG(Float64) under the ORDERED contract: PostgreSQL's float8_accum in
  // input order (stage_ordered_float8.hpp), not the unordered sum.
  bool ordered{};
  // How the program reads a kCollect output: every read is an ST_Envelope
  // of it (bounds), an ST_ConvexHull of it (hull), an ST_Area of such a hull
  // (planar); and the operations of the ST_ConvexHull calls that read it.
  bool collect_bounds{};
  bool collect_hull{};
  bool collect_planar{};
  std::vector<std::uint64_t> hull_reads;
};

// One WINDOW function (CUGEO_GEOMETRY_CUDF_WINDOW_*), PostgreSQL 17 semantics.
enum class WindowKind : std::uint8_t {
  kRowNumber,
  kRank,
  kDenseRank,
  kPercentRank,
  kCumeDist,
  kNtile,
  kLag,
  kLead,
  kFirstValue,
  kLastValue,
  kCountRows,
  kCountValid,
  kSum,
  kAverage,
  kMin,
  kMax,
};

enum class FrameBoundKind : std::uint8_t {
  kUnboundedPreceding,
  kPreceding,
  kCurrentRow,
  kFollowing,
  kUnboundedFollowing,
};

// The type of a RANGE frame's offsets (CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_*), by the
// ordering key's type; kNone for ROWS/GROUPS and RANGE without offsets.
enum class RangeOffset : std::uint8_t { kNone, kInteger, kNumeric, kFloat64, kInterval };

struct FrameBound final {
  FrameBoundKind kind{};
  // kPreceding / kFollowing: ROWS rows or GROUPS peer groups; a RANGE
  // offset's word (a signed int64, float64 bits or an interval's signed
  // microseconds).
  std::uint64_t offset{};
  NumericOffset numeric{};    // a kNumeric RANGE offset
  IntervalOffset interval{};  // a kInterval RANGE offset's months and days
};

// ROWS offsets count rows; GROUPS offsets count peer groups; a RANGE
// CURRENT ROW bound is the row's ORDER BY peer group and a RANGE offset is
// added to or subtracted from the single ordering key.
enum class FrameUnit : std::uint8_t { kRows, kRange, kGroups };

struct WindowSpec final {
  WindowKind kind{};
  FrameUnit unit{FrameUnit::kRange};
  RangeOffset range{RangeOffset::kNone};
  FrameBound start{};
  FrameBound end{};
  std::uint64_t offset{};  // LAG / LEAD
  // Argument expressions over the Window's input (kNone when absent): the
  // value (or NTILE's bucket count), then LAG/LEAD's default.
  std::size_t arguments[2]{kNone, kNone};
  ValueType result{};
};

struct Field final {
  std::uint32_t id{};
  ValueType type{};
  std::uint32_t layout{};
  std::string_view name{};
  // A broadcast constant (see Expr::constant).
  bool constant{};
  // The Read output this value passes through unchanged (Read relation
  // index and its field ordinal), if any. Drives the READ-stage decode proof.
  std::size_t origin_read{kNone};
  std::size_t origin_ordinal{kNone};
  // A Result field's declared GeoArrow type (cugeo_geometry_cudf_geometry_type); 0 for
  // every other field.
  std::uint32_t geometry_type{};
  // A Result field's cugeo_geometry_cudf_program_field.srid_source; CUGEO_GEOMETRY_CUDF_SRID_DECLARED
  // for every other field.
  std::uint32_t srid_source{};
  // The field may hold a ring whose closure compares unequal
  // (StagePlan::unclosed_rings of the expression it is computed from).
  bool unclosed_rings{};
  // Every non-NULL row is a Point (StagePlan::points_only of the expression
  // it is computed from).
  bool points_only{};
  std::uint64_t read_decode{};
  // A Read output's planned decode (READ_FIELD geometry_family_mask):
  // CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION or 0.
  std::uint32_t decode_family{};
};

struct Relation final {
  RelKind kind{};
  std::size_t op_index{};
  std::size_t stage{};
  std::uint64_t relation_id{};
  std::size_t input{kNone};
  std::size_t right{kNone};
  std::size_t first_field{};
  std::size_t field_count{};
  // Filter / Join condition.
  std::size_t condition{kNone};
  // FILTER: the top-level ST_DWithin conjunct of `condition` whose per-row
  // distance a VALUE term binds a later ST_Distance of its two operands to
  // (Expr::dwithin_filter). Its frames publish that distance as
  // Frame::distance where the conjunct's point metric scan runs.
  std::size_t distance_conjunct{kNone};
  std::vector<std::size_t> parameter_quals;
  // Project expressions, Aggregate keys, Sort/TopK keys (by kind).
  std::size_t first_item{};
  std::size_t item_count{};
  std::size_t first_aggregate{};
  std::size_t aggregate_count{};
  // Window: PARTITION BY keys are items, ORDER BY keys sort_keys, and the
  // functions windows (Plan::windows()).
  std::size_t first_sort{};
  std::size_t sort_count{};
  std::size_t first_window{};
  std::size_t window_count{};
  std::uint64_t limit{};
  // Join: the right input is the constant (zero-or-one) side.
  bool right_constant{};
  // A LEFT SPATIAL_JOIN: every left input row without a matching pair is
  // emitted once, null-extended (its right input fields are NULL).
  bool left_join{};
  // A SEMI (ANTI) pair join: each left input row some (no) pair matched is
  // emitted once, with the left input's fields only (field_count); its ON
  // condition reads the pair's left ++ right fields (scope_fields_of).
  bool semi_join{};
  bool anti_join{};
  bool all_minimum{};
  // The fields this relation's own expressions read, when more than its
  // output (a SEMI / ANTI join's ON): they follow first_field.
  std::size_t scope_field_count{};
  // Output provably holds at most one row / exactly one row.
  bool zero_or_one{};
  bool exactly_one{};
  // Read: index into the binding's Read list (descriptor Read order).
  std::size_t read_index{kNone};
  // The LIMIT relation that surfaces required join errors
  // (contracts/limit.md), or kNone: they raise at once. A nested LIMIT
  // forwards a required error to the enclosing scope.
  std::size_t row_error_limit{kNone};
  // A Project (of a PROJECT stage)
  // read only by a TOP_K above 0, or by a SORT that only a LIMIT above 0
  // reads: that TOP_K or LIMIT, whose kept rows decide the row errors of the
  // items no sort key reads (StagePlan::deferred_item). A Read whose decoded
  // fields only such a Project's deferred items decode
  // (StagePlanBuilder::deferred_rejections): the same TOP_K or LIMIT, and
  // the Read keeps the rows a decode rejected for those items to mark.
  // kNone elsewhere.
  std::size_t row_error_winners{kNone};
  // A TOP_K or LIMIT whose membership errors pass through unshared
  // Projects and LIMITs to this outermost LIMIT. Filters and other
  // membership decisions stop the chain. kNone: demand is resolved here.
  std::size_t row_error_decider{kNone};
};

struct Stage final {
  std::size_t index{};
  std::uint64_t implementation{};
  std::uint64_t output_kind{};
  std::size_t first_relation{};
  std::size_t relation_count{};
  std::vector<std::size_t> inputs;
  // CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED: consumers read the whole output at once; a
  // paged or streamed output is collected first (stage_roles.hpp).
  bool materialized{};
  // Index of the stage's output relation (its last relational op).
  [[nodiscard]] std::size_t output() const noexcept {
    return first_relation + relation_count - 1;
  }
};

// SPATIAL_JOIN (inner): the join condition is a conjunction whose driving
// conjunct is a spatial predicate between two per-row geometry operands, each
// reading exactly one join input (stage_join.hpp); the other conjuncts are
// residuals. Which operand is the Point side is decided at
// run time from the observed geometry kinds.
struct SpatialJoinRegion final {
  std::size_t join{};  // the RelationalJoin relation
  Call predicate{};
  // SQL operands 0 and 1 (expressions over the join relation) and, for each,
  // whether it reads the join's left input (Relation::input) or its right
  // input (Relation::right).
  std::size_t operands[2]{};
  bool operand_reads_left[2]{};
  std::size_t radius{kNone};  // DWithin: FLOAT64 literal
  std::size_t left_fields{};  // field count of the left input
  // The ON condition's conjuncts as written, the predicate's among them
  // (`predicate_conjunct`). Any conjunct can settle rejection and absorb
  // another conjunct's row error.
  std::vector<std::size_t> conjuncts;
  std::size_t predicate_conjunct{kNone};
  // The other conjuncts as written, Boolean expressions over the join
  // relation evaluated per pair on every page: a pair is kept only when
  // each is TRUE.
  std::vector<std::size_t> residuals;
  // LEFT join: the left input is preserved (contract §10).
  bool left_join{};
  // SEMI / ANTI join: emits each left row some / no pair matched, once,
  // left fields only (Relation::semi_join / anti_join).
  bool semi_join{};
  bool anti_join{};
  // The join keeps a match state over its left input's rows.
  [[nodiscard]] bool preserves_left() const noexcept { return left_join || semi_join || anti_join; }
  // Keyed self-pairs, a join-condition fact read at admission: an INNER join
  // of two copies of one region relation's geometry column whose condition
  // compares two copies of one of its integer key columns strictly (`<`,
  // `>`, or `<>` under a symmetric predicate). The pair cursor applies the
  // comparison over one index (CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING), so
  // the comparison leaves the residuals. A run whose inputs stream or are
  // not the same rows runs the default pairs (stage_join.cpp).
  struct KeyedSelfPairs final {
    enum class Orientation : std::uint8_t {
      kAscending,   // left key < right key
      kDescending,  // left key > right key
      kUnequal,     // left key <> right key: each cursor pair in both orders
    };
    std::size_t keys[2]{};  // the key value read from the left and the right input
    Orientation orientation{};
    std::vector<std::size_t> residuals;  // `residuals` less the key comparison
  };
  std::optional<KeyedSelfPairs> keyed;
  // Why `keyed` is empty, for the admission record.
  std::string keyed_decline;
  // Point equality, a join-condition fact read at admission: an INNER join
  // whose predicate holds exactly at equal coordinates of two Points
  // (Intersects, Contains, Within, Covers, CoveredBy). A run whose operands
  // are both Points pairs equal coordinates by hash (stage_join.cpp).
  bool point_equality{};
};

// How one equality key pair hashes: the representation in which the two
// operands' key columns are equal exactly when `=` holds (the normalization
// the comparison itself applies, stage_region_shape.hpp equality_key).
struct EqualityKey final {
  enum class Form : std::uint8_t {
    kDirect,        // same type and physical layout: the values themselves
    kFloat64,       // PostgreSQL total-order INT64 keys (NaN = NaN, -0 = +0)
    kDecimal,       // DECIMAL128 at the common scale (fits 38 digits)
    kMillisSplit,   // timestamps or durations of mixed units: milliseconds and
                    // the sub-millisecond part (two columns), never widened
    kExactNumeric,  // a NUMERIC operand or a Decimal past 38 digits at the
                    // common scale: canonical sign/exponent/digit keys
  };
  Form form{};
  std::int32_t scale{};  // kDecimal: the common scale
};

// EQUI_JOIN (INNER, LEFT, SEMI or ANTI): the join condition is a
// conjunction; every conjunct `a = b` or `a IS NOT DISTINCT FROM b` whose
// operands are per-row values reading one join input each, of types an
// equality key relates (stage_region_shape.hpp equality_key), is a hash-join
// key pair; the other conjuncts are residuals, evaluated per pair on every
// page. With no key pair every row of one input pairs with every row of the
// other.
struct EquiJoinRegion final {
  std::size_t join{};  // the RelationalJoin relation
  std::size_t left_fields{};
  // Key pair k: left_keys[k] reads the left input (Relation::input),
  // right_keys[k] the right input (expressions over the join relation).
  // Empty: no key pair.
  std::vector<std::size_t> left_keys;
  std::vector<std::size_t> right_keys;
  // Key k is NULL-safe (IS NOT DISTINCT FROM: two NULLs match) rather than
  // `=` (a NULL never matches).
  std::vector<bool> null_safe;
  // Key pair k's hash representation.
  std::vector<EqualityKey> key_forms;
  // The other conjuncts as written, evaluated together over each page's pairs.
  std::vector<std::size_t> residuals;
  // A LEFT join: every left row no pair matched is emitted once,
  // null-extended.
  bool left_join{};
  // SEMI / ANTI join: emits each left row some / no pair matched, once,
  // left fields only (Relation::semi_join / anti_join).
  bool semi_join{};
  bool anti_join{};
  [[nodiscard]] bool preserves_left() const noexcept { return left_join || semi_join || anti_join; }
};

// KNN_JOIN: every query row of the join's left input (Relation::input)
// paired with its fixed-k or all-minimum target rows of the right input (Relation::right)
// by planar distance. `query` and `target` are the two SQL operands,
// expressions over the join relation reading only the left / right fields.
struct KnnJoinRegion final {
  std::size_t join{};
  std::size_t query{};
  std::size_t target{};
  std::uint64_t k{};
  bool all_minimum{};
  std::optional<double> max_distance;
  std::size_t left_fields{};
  // CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST: a NULL distance (a NULL or EMPTY
  // operand, or a distance not below FLT_MAX) ranks after every present
  // one, so each query row pairs with min(k, target rows) targets;
  // otherwise such pairs are not formed.
  bool rank_absent_last{};
};

class StagePlan final {
 public:
  struct ScalarProvider final {
    std::size_t stage{kNone};
    std::size_t ordinal{kNone};
  };

  // Validates `descriptor` as a stage program and chooses each stage's
  // strategy by `choice`. The descriptor must outlive the plan (the plan
  // keeps name views into its bytes).
  explicit StagePlan(cugeo_geometry_cudf_program_desc const& descriptor,
                     StrategyChoice choice = StrategyChoice::kRuleTable);

  [[nodiscard]] cugeo_geometry_cudf_program_desc const& descriptor() const noexcept {
    return *descriptor_;
  }
  [[nodiscard]] std::span<Stage const> stages() const noexcept { return stages_; }
  // Stage `stage`'s consumer demand terms (cugeo_geometry_cudf_stage_demand), bound by
  // program validation.
  [[nodiscard]] std::span<cugeo_geometry_cudf_stage_demand const> demands(std::size_t stage) const noexcept;
  // The strategy chosen for stage `stage` (stage_strategy.hpp).
  [[nodiscard]] StageStrategy const& strategy(std::size_t stage) const {
    return strategies_.at(stage);
  }
  // The fused chain whose consumer is stage `stage` (stage_segments.hpp), or
  // null when no chain forms into it.
  [[nodiscard]] FusedChain const* chain_into(std::size_t stage) const noexcept;
  // The labels (segment_label) of the fused chains stage `stage` belongs to
  // or consumes.
  [[nodiscard]] std::vector<std::string> segment_labels(std::size_t stage) const;
  [[nodiscard]] std::span<Relation const> relations() const noexcept {
    return relations_;
  }
  [[nodiscard]] std::span<Expr const> expressions() const noexcept {
    return expressions_;
  }
  // The number of point-pair metric slots (Expr::point_pair_metric).
  [[nodiscard]] std::size_t point_pair_metrics() const noexcept {
    return point_pair_metrics_;
  }
  [[nodiscard]] std::span<std::size_t const> arguments() const noexcept {
    return arguments_;
  }
  [[nodiscard]] std::span<SortKey const> sort_keys() const noexcept {
    return sort_keys_;
  }
  [[nodiscard]] std::span<std::size_t const> items() const noexcept {
    return items_;
  }
  // Whether items()[item], an item of a Project with row_error_winners, is
  // read by no sort key, so its row errors raise only on the rows that
  // relation keeps.
  [[nodiscard]] bool deferred_item(std::size_t item) const { return deferred_items_.at(item); }
  [[nodiscard]] std::span<AggregateSpec const> aggregates() const noexcept {
    return aggregates_;
  }
  [[nodiscard]] std::span<WindowSpec const> windows() const noexcept { return windows_; }
  // Every expression a Window evaluates over its input rows: its partition
  // keys, ordering keys and function arguments.
  [[nodiscard]] std::vector<std::size_t> window_reads(Relation const& relation) const;
  [[nodiscard]] std::span<Field const> fields() const noexcept { return fields_; }

  [[nodiscard]] std::span<Field const> fields_of(std::size_t relation) const;
  // The fields `relation`'s own expressions read (Relation::scope_field_count).
  [[nodiscard]] std::span<Field const> scope_fields_of(std::size_t relation) const;
  [[nodiscard]] std::span<std::size_t const> call_arguments(
      Expr const& expression) const;
  // Whether expression `index` is the non-null Boolean literal TRUE.
  [[nodiscard]] bool true_literal(std::size_t index) const;
  // Geometry whose lineage reaches a Read, through labels or projected fields.
  [[nodiscard]] bool source_geometry(std::size_t index) const;
  // Whether expression `index` may hold a polygonal ring whose first and last
  // vertices compare unequal: it calls ST_MakeEnvelope, whose ring a NaN
  // ordinate leaves unclosed, or reads a field that may hold one
  // (Field::unclosed_rings). A decoded or literal geometry holds finite
  // ordinates.
  [[nodiscard]] bool unclosed_rings(std::size_t index) const;
  // Whether every non-NULL row of geometry expression `index` is a Point: an
  // ST_MakePoint call, a Point or NULL literal, ST_SetSRID of one, a CASE
  // whose arms both are, a COALESCE whose arguments all are, or a field
  // computed from one (Field::points_only).
  [[nodiscard]] bool points_only(std::size_t index) const;
  [[nodiscard]] cugeo_geometry_cudf_program_operation const& operation(
      std::size_t index) const noexcept {
    return descriptor_->operations[index];
  }
  // Read relations in descriptor Read order (the binding's Read order).
  [[nodiscard]] std::span<std::size_t const> reads() const noexcept {
    return reads_;
  }
  [[nodiscard]] SpatialJoinRegion const& spatial_join(std::size_t stage) const;
  [[nodiscard]] EquiJoinRegion const& equi_join(std::size_t stage) const;
  [[nodiscard]] KnnJoinRegion const& knn_join(std::size_t stage) const;
  // The RESULT stage's input relation.
  [[nodiscard]] std::size_t result_input() const noexcept {
    return result_input_;
  }
  // READ-stage decode proof (contract §6): the Binary Read output field is
  // used only through exact geom_from_wkb decodes (at least one), wherever
  // its value flows, so a source adapter may bind its decoded sidecar.
  [[nodiscard]] bool read_field_decoded(std::size_t read_relation,
                                        std::size_t ordinal) const;
  [[nodiscard]] bool read_field_point_xy(std::size_t read_relation, std::size_t ordinal) const;
  [[nodiscard]] bool checked_xy_points(std::size_t expression) const;
  // The planned decode (Field::decode_family) of the Read field geometry
  // expression `expression` decodes; 0 for any other geometry.
  [[nodiscard]] std::uint32_t decode_family(std::size_t expression) const;
  [[nodiscard]] Field const* source_geometry_field(std::size_t expression) const;
  // Whether every geom_from_wkb over the Binary Read output field (at least
  // one) is consumed only as the operand of ST_IsEmpty, so the field may be
  // bound to its WKB and emptiness read from the record headers, with no
  // decode. Such a field is not read_field_decoded; it may still be
  // read raw.
  [[nodiscard]] bool read_field_emptiness(std::size_t read_relation,
                                          std::size_t ordinal) const;
  [[nodiscard]] bool read_field_program_decoded(std::size_t read_relation,
                                                std::size_t ordinal) const;
  [[nodiscard]] bool read_field_collection_member(std::size_t read_relation,
                                                  std::size_t ordinal) const;
  // Whether that Binary Read output field is read raw: the RESULT publishes
  // it or a MIN/MAX aggregate takes it as its argument.
  [[nodiscard]] bool read_field_raw(std::size_t read_relation, std::size_t ordinal) const;
  // The geom_from_wkb occurrence ids over that field (sorted, unique).
  [[nodiscard]] std::span<std::uint64_t const> decode_occurrences(
      std::size_t read_relation, std::size_t ordinal) const;
  // Whether output field `ordinal` of `relation` is read by any expression
  // a stage evaluates, published by the RESULT, or passed unchanged to a
  // consumer relation whose copy of it is (FILTER, SORT, TOP_K, LIMIT,
  // RESULT, a join's side; every input field of a SCALARIZE). A PROJECT
  // item that only forwards its input field reads it only when the item's
  // own output is live. A kPositionalRankJoin condition and kPresorted SORT
  // keys are not evaluated.
  [[nodiscard]] bool field_live(std::size_t relation, std::size_t ordinal) const;
  // Whether a field reaches the RESULT without crossing another PROJECT.
  [[nodiscard]] bool field_published(std::size_t relation, std::size_t ordinal) const;
  // Whether a breaker relation (SORT, TOP_K, LIMIT, RESULT) must keep field
  // `ordinal` of the rows it holds: any expression reads it (an item nobody
  // reads included, since fused evaluators evaluate every item) or passes it
  // to a consumer that does, or its own sort keys read it (they are
  // evaluated again over the kept rows).
  [[nodiscard]] bool kept_field_live(std::size_t relation, std::size_t ordinal) const;
  // Scalarize provenance of a scope-field slot, or {kNone, kNone}.
  [[nodiscard]] ScalarProvider scalar_provider(std::size_t relation, std::size_t ordinal) const;
  // A live occurrence may read this provider under CASE / AND / OR guards.
  // This is potential use, not an evaluation mask or exclusive demand.
  [[nodiscard]] bool conditional_scalar(std::size_t stage) const;

  // The field liveness sweep: Field expressions read their fields except
  // the `unevaluated` ones (with `expressions`), forwarding Project items
  // only when live (with `precise`), and the RESULT reads every field.
  [[nodiscard]] std::vector<bool> live_fields(std::vector<bool> const& forwarding,
                                              std::vector<bool> const& unevaluated, bool precise,
                                              bool expressions) const;

 private:
  // Recomputes field_live_ without the reads the chosen strategies do not
  // evaluate.
  void drop_unevaluated_reads();

  cugeo_geometry_cudf_program_desc const* descriptor_{};
  std::vector<Stage> stages_;
  std::vector<StageStrategy> strategies_;
  std::vector<FusedChain> chains_;
  std::vector<Relation> relations_;
  std::vector<Expr> expressions_;
  std::size_t point_pair_metrics_{};
  std::vector<std::size_t> arguments_;
  std::vector<SortKey> sort_keys_;
  std::vector<std::size_t> items_;
  // Per items_ entry (deferred_item).
  std::vector<bool> deferred_items_;
  std::vector<AggregateSpec> aggregates_;
  std::vector<WindowSpec> windows_;
  std::vector<Field> fields_;
  std::vector<std::size_t> reads_;
  std::vector<SpatialJoinRegion> spatial_join_regions_;
  std::vector<EquiJoinRegion> equi_join_regions_;
  std::vector<KnnJoinRegion> knn_join_regions_;
  std::vector<std::size_t> region_of_stage_;
  std::size_t result_input_{kNone};
  struct DecodeProof final {
    std::size_t read{};
    std::size_t ordinal{};
    bool raw_use{};
    bool emptiness_only{};
    std::vector<std::uint64_t> occurrences;
    bool program_decoded{};
    bool collection_member{};
  };
  std::vector<DecodeProof> decode_proofs_;
  // Per fields_ entry (field_live; and kept_field_live: every item's reads
  // and the breakers' key reads).
  std::vector<bool> field_live_;
  std::vector<bool> field_published_;
  std::vector<bool> field_kept_;
  std::vector<bool> key_read_;
  std::vector<ScalarProvider> scalar_providers_;
  std::vector<bool> conditional_scalars_;

  friend class StagePlanBuilder;
};

// SQL-facing name of a CUGEO_GEOMETRY_CUDF_IMPL_* value, or nullptr outside the
// closed set.
[[nodiscard]] char const* known_implementation_name(std::uint64_t implementation) noexcept;
// known_implementation_name() for diagnostics: "unknown" outside the closed set.
[[nodiscard]] char const* implementation_name(std::uint64_t implementation) noexcept;

// Whether this build's stage executor runs the implementation; programs
// naming one it does not run are CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE.
[[nodiscard]] bool has_stage_executor(std::uint64_t implementation) noexcept;


}
