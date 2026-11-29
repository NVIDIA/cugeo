// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_executor_support.hpp"

#include "cugeo/geometry/cudf/api.h"
#include "stage_plan/stage_runtime.hpp"

#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <utility>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;
using sb::WindowFnSpec;
using sb::WindowFrameSpec;

// The trip fields every window program reads, in this order (native
// columns 0..6); each WINDOW appends its functions after them.
std::vector<std::uint32_t> const kRead{trip::kId,         trip::kFare,       trip::kTip,
                                       trip::kVendor,     trip::kPassengers, trip::kPickupTsUs,
                                       trip::kBig,        trip::kRideMs};

enum class Rows : std::uint8_t { kAll, kFinite, kTail, kNone };

struct Program final {
  StageProgramBuilder& b;
  std::uint64_t relation{};
  std::vector<sb::FieldSpec> fields;
  std::uint32_t next_id{100};

  std::uint64_t field(std::uint32_t id) { return b.field_in(relation, id); }
  // A function's output: a fresh field id of type `type`.
  sb::FieldSpec output(sb::Type type) {
    auto const id = next_id++;
    return {id, "w" + std::to_string(id), type};
  }
  // The type a value function (LAG, FIRST_VALUE, MIN, ...) returns.
  sb::Type nullable_of(std::uint64_t occurrence) {
    auto type = b.occurrence_type(occurrence);
    type.nullable = true;
    return type;
  }
};

// READ trip, then FILTER to `rows`: id < 1040 (the finite tips), id >= 1031
// (the two huge tips and no infinite one) or id < 0 (no row).
Program read_trip(StageProgramBuilder& b, Rows rows) {
  Program p{b, 0, {}, 100};
  for (auto const id : kRead) p.fields.push_back(sb::trip_field(id));
  p.relation = b.read(sb::kTrip, sb::kTripRows, p.fields);
  if (rows == Rows::kAll) return p;
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const id = b.field_in(p.relation, trip::kId);
  auto const bound = [&](std::int64_t value) {
    return b.literal(sb::int64(false), true, sb::signed_bits(value));
  };
  std::uint64_t condition{};
  switch (rows) {
    case Rows::kFinite:
      condition = sb::compare(b, "core:less_than", "int64", {id, bound(1040)});
      break;
    case Rows::kTail:
      condition = sb::not_(b, sb::compare(b, "core:less_than", "int64", {id, bound(1031)}));
      break;
    default:
      condition = sb::compare(b, "core:less_than", "int64", {id, bound(0)});
      break;
  }
  p.relation = b.filter(p.relation, condition);
  return p;
}

using Functions = std::function<std::vector<WindowFnSpec>(Program&)>;

// One WINDOW stage over the program's relation.
void window(Program& p, std::vector<std::uint32_t> const& partition,
            std::vector<sb::KeySpec> const& order_fields, Functions const& functions) {
  p.b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_WINDOW, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> keys;
  for (auto const id : partition) keys.push_back(p.field(id));
  std::vector<sb::KeySpec> order;
  for (auto const& key : order_fields) {
    order.push_back({p.field(static_cast<std::uint32_t>(key.occurrence)), key.descending,
                     key.nulls_first});
  }
  auto specs = functions(p);
  p.relation = p.b.window(p.relation, keys, order, specs);
  for (auto const& spec : specs) p.fields.push_back(spec.output);
}

// SORT by id, then RESULT.
void finish(Program& p) {
  p.b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  p.b.result(p.b.sort(p.relation, {{p.field(trip::kId), false, false}}));
}

WindowFnSpec fn(Program& p, std::uint32_t kind, std::vector<std::uint64_t> arguments,
                sb::Type result, WindowFrameSpec frame = {}, std::uint64_t offset = 0) {
  return {kind, std::move(arguments), p.output(result), frame, offset};
}

WindowFrameSpec rows(std::uint32_t start, std::uint64_t start_offset, std::uint32_t end,
                     std::uint64_t end_offset) {
  return {CUGEO_GEOMETRY_CUDF_FRAME_ROWS, start, start_offset, end, end_offset, 0, {}, {}};
}
WindowFrameSpec range(std::uint32_t start, std::uint32_t end) {
  return {CUGEO_GEOMETRY_CUDF_FRAME_RANGE, start, 0, end, 0, 0, {}, {}};
}
WindowFrameSpec groups(std::uint32_t start, std::uint64_t start_offset, std::uint32_t end,
                       std::uint64_t end_offset) {
  return {CUGEO_GEOMETRY_CUDF_FRAME_GROUPS, start, start_offset, end, end_offset, 0, {}, {}};
}

// A RANGE frame with offsets of CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_* type `type`.
WindowFrameSpec ranged(std::uint32_t type, std::uint32_t start, std::uint64_t start_offset,
                       std::uint32_t end, std::uint64_t end_offset) {
  return {CUGEO_GEOMETRY_CUDF_FRAME_RANGE, start, start_offset, end, end_offset, type, {}, {}};
}
WindowFrameSpec numeric_range(std::uint32_t start, std::string start_offset, std::uint32_t end,
                              std::string end_offset) {
  return {CUGEO_GEOMETRY_CUDF_FRAME_RANGE, start, 0, end, 0, CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_NUMERIC,
          std::move(start_offset), std::move(end_offset)};
}
// An interval RANGE offset: months, days and microseconds.
struct IntervalOffset final {
  std::int32_t months;
  std::int32_t days;
  std::int64_t micros;
};
bool moves(std::uint32_t bound) {
  return bound == CUGEO_GEOMETRY_CUDF_FRAME_PRECEDING || bound == CUGEO_GEOMETRY_CUDF_FRAME_FOLLOWING;
}
WindowFrameSpec interval_range(std::uint32_t start, IntervalOffset start_offset, std::uint32_t end,
                               IntervalOffset end_offset) {
  auto const text = [](IntervalOffset value) {
    return std::to_string(value.months) + " " + std::to_string(value.days);
  };
  return {CUGEO_GEOMETRY_CUDF_FRAME_RANGE,
          start,
          static_cast<std::uint64_t>(start_offset.micros),
          end,
          static_cast<std::uint64_t>(end_offset.micros),
          CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTERVAL,
          moves(start) ? text(start_offset) : std::string{},
          moves(end) ? text(end_offset) : std::string{}};
}
std::uint64_t float_bits(double value) {
  std::uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}
constexpr std::uint64_t kMicrosPerHour = 3'600'000'000;

std::uint64_t int32_literal(StageProgramBuilder& b, std::int32_t value) {
  return b.literal(sb::int32(false), true, sb::signed_bits(value));
}

constexpr auto kUP = CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_PRECEDING;
constexpr auto kP = CUGEO_GEOMETRY_CUDF_FRAME_PRECEDING;
constexpr auto kCR = CUGEO_GEOMETRY_CUDF_FRAME_CURRENT_ROW;
constexpr auto kF = CUGEO_GEOMETRY_CUDF_FRAME_FOLLOWING;
constexpr auto kUF = CUGEO_GEOMETRY_CUDF_FRAME_UNBOUNDED_FOLLOWING;

sb::KeySpec asc(std::uint32_t id) { return {id, false, false}; }
sb::KeySpec desc(std::uint32_t id) { return {id, true, true}; }  // PostgreSQL's DESC default

void build_rank(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kAll);
  window(p, {trip::kVendor}, {desc(trip::kPassengers)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_RANK, {}, sb::int64(false)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_DENSE_RANK, {}, sb::int64(false)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_PERCENT_RANK, {}, sb::float64(false)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_CUME_DIST, {}, sb::float64(false))};
  });
  window(p, {trip::kVendor}, {desc(trip::kPassengers), asc(trip::kId)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER, {}, sb::int64(false)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_NTILE, {int32_literal(q.b, 3)}, sb::int32(true))};
  });
  finish(p);
}

void build_running(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kFinite);
  window(p, {trip::kVendor}, {asc(trip::kPassengers)}, [](Program& q) {
    auto const tip = q.field(trip::kTip);
    auto const passengers = q.field(trip::kPassengers);
    auto const fare = q.field(trip::kFare);
    auto const big = q.field(trip::kBig);
    auto const ts = q.field(trip::kPickupTsUs);
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_VALID, {tip}, sb::int64(false)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {passengers}, sb::int64(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {big}, sb::decimal(38, 0, true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {fare}, sb::decimal(38, 2, true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_AVERAGE, {passengers}, sb::numeric(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_AVERAGE, {fare}, sb::numeric(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {tip}, sb::float64(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_AVERAGE, {tip}, sb::float64(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {tip}, sb::float64(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MAX, {tip}, sb::float64(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {ts}, q.nullable_of(ts)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MAX, {ts}, q.nullable_of(ts)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_FIRST_VALUE, {passengers}, sb::int32(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LAST_VALUE, {passengers}, sb::int32(true))};
  });
  finish(p);
}

void build_whole(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kFinite);
  window(p, {trip::kPassengers}, {}, [](Program& q) {
    auto const vendor = q.field(trip::kVendor);
    auto const fare = q.field(trip::kFare);
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {q.field(trip::kTip)}, sb::float64(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {vendor}, sb::text(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MAX, {vendor}, sb::text(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_AVERAGE, {q.field(trip::kBig)}, sb::numeric(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {fare}, sb::decimal(38, 2, true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {fare}, q.nullable_of(fare)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MAX, {fare}, q.nullable_of(fare)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_VALID, {vendor}, sb::int64(false))};
  });
  finish(p);
}

void build_rows(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kFinite);
  window(p, {trip::kVendor}, {asc(trip::kId)}, [](Program& q) {
    auto const tip = q.field(trip::kTip);
    auto const passengers = q.field(trip::kPassengers);
    auto const fare = q.field(trip::kFare);
    auto const ts = q.field(trip::kPickupTsUs);
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {passengers}, sb::int64(true), rows(kP, 2, kF, 1)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {tip}, sb::float64(true), rows(kF, 1, kF, 3)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MAX, {fare}, q.nullable_of(fare), rows(kP, 3, kP, 1)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {ts}, q.nullable_of(ts), rows(kCR, 0, kUF, 0)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_VALID, {tip}, sb::int64(false), rows(kUP, 0, kP, 1)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_AVERAGE, {tip}, sb::float64(true), rows(kCR, 0, kCR, 0)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_FIRST_VALUE, {fare}, q.nullable_of(fare), rows(kF, 1, kUF, 0)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LAST_VALUE, {tip}, sb::float64(true), rows(kP, 2, kP, 2)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_AVERAGE, {q.field(trip::kBig)}, sb::numeric(true), rows(kP, 1, kF, 1)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MAX, {passengers}, sb::int32(true), rows(kF, 5, kF, 7)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {fare}, sb::decimal(38, 2, true), rows(kUP, 0, kUF, 0)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false), rows(kF, 2, kF, 1))};
  });
  finish(p);
}

void build_range(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kFinite);
  window(p, {trip::kVendor}, {desc(trip::kPassengers)}, [](Program& q) {
    auto const tip = q.field(trip::kTip);
    auto const passengers = q.field(trip::kPassengers);
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {q.field(trip::kBig)}, sb::decimal(38, 0, true), range(kCR, kUF)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MAX, {tip}, sb::float64(true), range(kCR, kCR)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false), range(kUP, kUF)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LAST_VALUE, {passengers}, sb::int32(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_FIRST_VALUE, {passengers}, sb::int32(true), range(kCR, kUF)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {tip}, sb::float64(true), range(kCR, kUF)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {passengers}, sb::int64(true), range(kCR, kCR)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_RANK, {}, sb::int64(false))};
  });
  finish(p);
}

void build_groups(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kFinite);
  window(p, {trip::kVendor}, {asc(trip::kPassengers)}, [](Program& q) {
    auto const tip = q.field(trip::kTip);
    auto const passengers = q.field(trip::kPassengers);
    auto const fare = q.field(trip::kFare);
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {passengers}, sb::int64(true), groups(kP, 1, kCR, 0)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false), groups(kF, 1, kF, 2)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MAX, {fare}, q.nullable_of(fare), groups(kP, 2, kP, 1)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {fare}, q.nullable_of(fare), groups(kP, 1, kF, 1)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {tip}, sb::float64(true), groups(kP, 1, kF, 1)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_VALID, {tip}, sb::int64(false), groups(kCR, 0, kUF, 0)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LAST_VALUE, {passengers}, sb::int32(true), groups(kCR, 0, kF, 1)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_FIRST_VALUE, {passengers}, sb::int32(true), groups(kP, 2, kCR, 0)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_AVERAGE, {q.field(trip::kBig)}, sb::numeric(true),
           groups(kUP, 0, kF, 1)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false), groups(kP, 3000000000ULL, kCR, 0)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {passengers}, sb::int64(true), groups(kF, 2, kF, 1))};
  });
  finish(p);
}

void build_groups_desc(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kAll);
  window(p, {}, {desc(trip::kPassengers)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false), groups(kP, 1, kF, 1)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {q.field(trip::kBig)}, sb::decimal(38, 0, true),
           groups(kP, 1, kCR, 0)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {q.field(trip::kId)}, sb::int64(true), groups(kCR, 0, kCR, 0))};
  });
  finish(p);
}

// RANGE frames with offsets: each ordering key type, both directions.
void build_range_offsets(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kFinite);
  window(p, {trip::kVendor}, {asc(trip::kPassengers)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
           ranged(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER, kP, 1, kF, 1))};
  });
  window(p, {trip::kVendor}, {desc(trip::kPassengers)}, [](Program& q) {
    return std::vector<WindowFnSpec>{fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {q.field(trip::kTip)},
                                        sb::float64(true),
                                        ranged(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER, kP, 2, kCR, 0))};
  });
  window(p, {}, {asc(trip::kFare)}, [](Program& q) {
    return std::vector<WindowFnSpec>{fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
                                        numeric_range(kP, "15e-1", kF, "25e-2"))};
  });
  window(p, {}, {desc(trip::kTip)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {q.field(trip::kId)}, sb::int64(true),
           ranged(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_FLOAT64, kP, float_bits(0.5), kF, float_bits(INFINITY)))};
  });
  window(p, {}, {asc(trip::kPickupTsUs)}, [](Program& q) {
    return std::vector<WindowFnSpec>{fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
                                        interval_range(kP, {0, 0, kMicrosPerHour}, kF,
                                                       {0, 0, kMicrosPerHour / 2}))};
  });
  window(p, {}, {desc(trip::kPickupTsUs)}, [](Program& q) {
    return std::vector<WindowFnSpec>{fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MAX, {q.field(trip::kId)}, sb::int64(true),
                                        interval_range(kP, {0, 2, 0}, kP, {0, 1, 0}))};
  });
  window(p, {}, {asc(trip::kRideMs)}, [](Program& q) {
    return std::vector<WindowFnSpec>{fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
                                        interval_range(kP, {0, 0, kMicrosPerHour / 6}, kCR, {}))};
  });
  window(p, {}, {asc(trip::kBig)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
           ranged(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER, kP, 9223372036854775807ULL, kF, 1000))};
  });
  finish(p);
}

// Interval offsets with calendar months over Timestamp (PostgreSQL's
// timestamp +/- interval) and Duration keys (a month is 30 days), both
// directions, mixed-sign fields.
void build_range_calendar(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kAll);
  window(p, {trip::kVendor}, {asc(trip::kPickupTsUs)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
           interval_range(kP, {1, 0, 0}, kF, {1, 2, 0})),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MAX, {q.field(trip::kId)}, sb::int64(true),
           interval_range(kF, {0, 10, 0}, kF, {2, -20, kMicrosPerHour}))};
  });
  window(p, {}, {desc(trip::kPickupTsUs)}, [](Program& q) {
    return std::vector<WindowFnSpec>{fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {q.field(trip::kId)}, sb::int64(true),
                                        interval_range(kP, {2, -20, 0}, kCR, {}))};
  });
  window(p, {}, {asc(trip::kRideMs)}, [](Program& q) {
    return std::vector<WindowFnSpec>{fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
                                        interval_range(kP, {1, -29, 0}, kCR, {}))};
  });
  finish(p);
}

// Float64 keys with NaN and +-Infinity: infinite offsets from infinite keys.
void build_range_float_keys(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kAll);
  window(p, {}, {asc(trip::kTip)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
           ranged(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_FLOAT64, kP, float_bits(INFINITY), kF, float_bits(1.0))),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {q.field(trip::kId)}, sb::int64(true),
           ranged(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_FLOAT64, kCR, 0, kF, float_bits(INFINITY)))};
  });
  window(p, {}, {desc(trip::kTip)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
           ranged(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_FLOAT64, kF, float_bits(0.0), kF, float_bits(2.0)))};
  });
  finish(p);
}

// Decimal offsets between two key units: a FOLLOWING start and a PRECEDING
// end round the offset up, the other bounds down.
void build_range_decimal_fractions(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kFinite);
  window(p, {}, {asc(trip::kFare)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
           numeric_range(kF, "5e-3", kF, "1004e-3")),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
           numeric_range(kP, "2505e-3", kP, "1e-3"))};
  });
  window(p, {}, {desc(trip::kFare)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MIN, {q.field(trip::kId)}, sb::int64(true),
           numeric_range(kF, "375e-3", kF, "3e0")),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_MAX, {q.field(trip::kId)}, sb::int64(true),
           numeric_range(kP, "3e0", kP, "375e-3"))};
  });
  window(p, {}, {asc(trip::kFare)}, [](Program& q) {
    return std::vector<WindowFnSpec>{fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
                                        numeric_range(kP, "375e-3", kF, "375e-3"))};
  });
  finish(p);
}

void build_range_negative(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kAll);
  window(p, {}, {asc(trip::kPassengers)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false),
           ranged(CUGEO_GEOMETRY_CUDF_RANGE_OFFSET_INTEGER, kP, static_cast<std::uint64_t>(-1), kCR, 0))};
  });
  finish(p);
}

void build_offsets(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kAll);
  window(p, {trip::kVendor}, {asc(trip::kId)}, [](Program& q) {
    auto const tip = q.field(trip::kTip);
    auto const passengers = q.field(trip::kPassengers);
    auto const fare = q.field(trip::kFare);
    auto const ts = q.field(trip::kPickupTsUs);
    auto const minus_one = q.b.literal(sb::int64(false), true, sb::signed_bits(-1));
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LAG, {tip}, sb::float64(true), {}, 1),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LEAD, {fare}, q.nullable_of(fare), {}, 2),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LAG, {q.field(trip::kId), minus_one}, sb::int64(true), {}, 1),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LEAD, {ts}, q.nullable_of(ts), {}, 1),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LAG, {passengers}, sb::int32(true), {}, 0),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LEAD, {passengers, int32_literal(q.b, 7)}, sb::int32(true), {}, 100),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LAG, {q.field(trip::kBig)}, sb::int64(true), {}, 3),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LEAD, {q.field(trip::kVendor)}, sb::text(true), {}, 1),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LAG, {tip, q.field(trip::kTip)}, sb::float64(true), {}, 1),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_NTILE, {passengers}, sb::int32(true))};
  });
  finish(p);
}

void build_single(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kAll);
  window(p, {trip::kId}, {asc(trip::kTip)}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_RANK, {}, sb::int64(false)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_PERCENT_RANK, {}, sb::float64(false)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_CUME_DIST, {}, sb::float64(false)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_NTILE, {int32_literal(q.b, 2)}, sb::int32(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_LAG, {q.field(trip::kId)}, sb::int64(true), {}, 1),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {q.field(trip::kTip)}, sb::float64(true)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false)),
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER, {}, sb::int64(false))};
  });
  finish(p);
}

void build_float_keys(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kAll);
  window(p, {}, {desc(trip::kTip)}, [](Program& q) {
    return std::vector<WindowFnSpec>{fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_RANK, {}, sb::int64(false)),
                                     fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_DENSE_RANK, {}, sb::int64(false)),
                                     fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, sb::int64(false))};
  });
  finish(p);
}

void build_empty(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kNone);
  window(p, {}, {asc(trip::kId)}, [](Program& q) {
    return std::vector<WindowFnSpec>{fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER, {}, sb::int64(false))};
  });
  window(p, {}, {}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {q.field(trip::kTip)}, sb::float64(true))};
  });
  finish(p);
}

void build_overflow(StageProgramBuilder& b, bool bounded) {
  auto p = read_trip(b, Rows::kTail);
  window(p, {}, {asc(trip::kId)}, [bounded](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_SUM, {q.field(trip::kTip)}, sb::float64(true),
           bounded ? rows(kCR, 0, kF, 1) : WindowFrameSpec{})};
  });
  finish(p);
}

void build_ntile_zero(StageProgramBuilder& b) {
  auto p = read_trip(b, Rows::kAll);
  window(p, {}, {}, [](Program& q) {
    return std::vector<WindowFnSpec>{
        fn(q, CUGEO_GEOMETRY_CUDF_WINDOW_NTILE, {int32_literal(q.b, 0)}, sb::int32(true))};
  });
  finish(p);
}

// The captured multiple-date RANGE case uses two days PRECEDING so both
// shifted keys are valid: only the Date-to-Timestamp widening rejects them.
void range_dates_out_of_range(Context const& context, Executor& executor, bool streamed) {
  constexpr auto kInput = "we";
  constexpr auto kDomain = "window_date_rows";
  constexpr sb::Type date_type{CUGEO_GEOMETRY_CUDF_TYPE_DATE, 0, 0, 0, 0, true};
  std::vector<std::optional<std::int64_t>> const ids{3200, 3201};
  std::vector<std::optional<std::int32_t>> const dates{106762940, 106762941};
  auto const import = [&](std::size_t first, std::size_t last) {
    TableImport table(context, last - first);
    table.fixed<std::int64_t>(1, "id", sb::int64(false), {ids.begin() + first, ids.begin() + last});
    table.fixed<std::int32_t>(2, "d", date_type, {dates.begin() + first, dates.begin() + last});
    return table.import(kInput, kDomain);
  };
  auto* whole = import(0, ids.size());
  Chunks chunks;
  chunks.input_id = kInput;
  chunks.total_rows = ids.size();
  if (streamed) append_chunks(chunks, std::vector<std::size_t>{0, 1, ids.size()}, import);
  auto const build = [&](StageProgramBuilder& b) {
    auto const input = b.read(kInput, kDomain,
                              {{1, "id", sb::int64(false)}, {2, "d", date_type}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_WINDOW, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const output = b.window(
        input, {}, {{b.field_in(input, 2), false, false}},
        {{CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, {3, "count", sb::int64(false)},
          interval_range(kP, {0, 2, 0}, kCR, {}), 0}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(output, {b.field_in(output, 1), b.field_in(output, 3)},
                       {{1, "id", sb::int64(false)}, {3, "count", sb::int64(false)}}));
  };
  auto const result = execute(executor, build, {{kInput, whole}}, streamed ? &chunks : nullptr);
  expect_status(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE, result,
                streamed ? "win_range_dates_out_of_range_streamed" : "win_range_dates_out_of_range");
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(whole);
}

// ST_Intersects of the i-th rows of two Reads, as the eager Series API plans
// it: ROW_NUMBER() OVER () of each Read, an inner rank equality, a sort by
// the left rank. With the rule table's strategies (ORDINAL_RANKS,
// POSITIONAL_RANK_JOIN, PRESORTED) the run sorts nothing, writes no rank
// column and builds no hash table; with every stage DEFAULT it does all
// three. Both match `expected`, resident and streamed, at row id origins 0
// and 17, in one join page and in pages of at most 3 pairs, where each page
// slices one row id column from each input whose rows it does not span.
void positional_intersects_case(Context const& context, Executor& executor, bool stream_right,
                                std::size_t right_rows, std::vector<char const*> const& left,
                                std::vector<char const*> const& right,
                                std::vector<std::optional<bool>> const& expected,
                                std::uint32_t left_family, std::uint32_t right_family,
                                std::vector<std::size_t> const& bounds) {
  auto const import = [&](bool rhs, std::size_t first, std::size_t last) {
    auto const& data = rhs ? right : left;
    TableImport table(context, last - first);
    table.geometry(rhs ? 3 : 1, "g", true,
                   decode_wkb(context, {data.begin() + first, data.begin() + last}, CUGEO_GEOMETRY_CUDA_ANY,
                              0, nullptr, rhs ? right_family : left_family));
    return table.import(rhs ? "second" : "first", rhs ? "second_rows" : "first_rows");
  };
  auto* a = import(false, 0, left.size());
  auto* b = import(true, 0, right_rows);
  Chunks chunks;
  chunks.input_id = stream_right ? "second" : "first";
  chunks.total_rows = stream_right ? right_rows : left.size();
  append_chunks(chunks, bounds, [&](auto first, auto last) {
    return import(stream_right, first, last);
  });
  auto const build = [=](StageProgramBuilder& builder) {
    auto const a = builder.read("first", "first_rows", {{1, "g", sb::geometry(left_family, true)}});
    auto const b = builder.read("second", "second_rows", {{3, "g", sb::geometry(right_family, true)}});
    auto const number = [&](auto read, std::uint32_t id, std::uint32_t family) {
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_WINDOW, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const window = builder.window(read, {}, {},
          {{CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER, {}, {id + 1, "rank", sb::int64(false)}, {}, 0}});
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      return builder.project(window, {builder.field_in(window, id), builder.field_in(window, id + 1)},
                             {{id, "g", sb::geometry(family, true)}, {id + 1, "rank", sb::int64(false)}});
    };
    auto const x = number(a, 1, left_family);
    auto const y = number(b, 3, right_family);
    builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const join = builder.join(x, y, sb::compare(builder, "core:equal", "int64",
                                                    {builder.field_in(x, 2), builder.field_in(y, 4)}));
    builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const sort = builder.sort(join, {{builder.field_in(join, 2), false, false}});
    builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const predicate = sb::spatial_predicate(builder, "spatial:intersects",
                                                builder.field_in(sort, 1), builder.field_in(sort, 3));
    builder.result(builder.project(sort, {predicate}, {{5, "value", sb::boolean(true)}}));
  };
  for (auto const& [strategies, capacity] : std::initializer_list<std::pair<bool, std::uint64_t>>{
           {true, 0}, {true, 3}, {false, 0}}) {
    for (auto* stream : {static_cast<Chunks*>(nullptr), &chunks}) {
      for (auto const origin : {std::uint64_t{0}, std::uint64_t{17}}) {
        if (stream == nullptr && origin != 0) continue;
        if (stream != nullptr) {
          for (std::size_t i = 0; i < bounds.size() - 1; ++i)
            stream->firsts[i] = bounds[i] + origin;
        }
        stage::StageRuntimeTestHooks hooks;
        hooks.spatial_join_page_capacity = capacity;
        stage::set_stage_runtime_test_hooks(&hooks);
        if (!strategies) CHECK(::setenv("CUGEO_GEOMETRY_CUDF_STRATEGIES", "default", 1) == 0, "force DEFAULT");
        auto const run = execute(executor, build, {{"first", a}, {"second", b}}, stream);
        ::unsetenv("CUGEO_GEOMETRY_CUDF_STRATEGIES");
        stage::set_stage_runtime_test_hooks(nullptr);
        expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, run, strategies ? "positional rank join" : "DEFAULT strategies");
        CHECK(run.result->rows == right_rows, "positional prefix length");
        auto const& column = run.result->columns.at(0);
        for (std::size_t row = 0; row < right_rows; ++row) {
          CHECK(column.valid(row) == expected[row].has_value(), "positional validity at %zu (strategies=%d stream=%d origin=%llu): got %d expected %d", row,
                strategies, stream != nullptr, static_cast<unsigned long long>(origin),
                column.valid(row), expected[row].has_value());
          if (expected[row]) CHECK(column.fixed<bool>(row) == *expected[row], "positional value at %zu (strategies=%d stream=%d origin=%llu): got %d expected %d", row,
              strategies, stream != nullptr, static_cast<unsigned long long>(origin),
              column.fixed<bool>(row), *expected[row]);
        }
        if (strategies) {
          auto const total = std::min(left.size(), right_rows);
          auto const step = capacity == 0 ? std::max<std::size_t>(total, 1) : capacity;
          std::uint64_t pages = 0;
          std::uint64_t ids = 0;
          for (std::size_t first = 0; pages == 0 || first < total; first += step) {
            auto const last = std::min(total, first + step);
            ++pages;
            ids += (first != 0 || last != left.size()) + (first != 0 || last != right_rows);
          }
          CHECK(hooks.equi_join_pages == pages && hooks.sliced_id_columns == ids,
                "positional pages (capacity=%llu stream=%d origin=%llu): %llu pages, %llu sliced "
                "id columns; want %llu, %llu",
                static_cast<unsigned long long>(capacity), stream != nullptr,
                static_cast<unsigned long long>(origin),
                static_cast<unsigned long long>(hooks.equi_join_pages),
                static_cast<unsigned long long>(hooks.sliced_id_columns),
                static_cast<unsigned long long>(pages), static_cast<unsigned long long>(ids));
          CHECK(hooks.row_sorts == 0 && hooks.rank_columns == 0 && hooks.equi_join_builds == 0 &&
                    hooks.equi_join_pairs == right_rows,
                "positional rank join (stream=%d origin=%llu): %llu sorts, %llu rank columns, "
                "%llu hash builds, %llu pairs",
                stream != nullptr, static_cast<unsigned long long>(origin),
                static_cast<unsigned long long>(hooks.row_sorts),
                static_cast<unsigned long long>(hooks.rank_columns),
                static_cast<unsigned long long>(hooks.equi_join_builds),
                static_cast<unsigned long long>(hooks.equi_join_pairs));
        } else if (right_rows != 0) {
          CHECK(hooks.row_sorts == 3 && hooks.rank_columns == 2 && hooks.equi_join_builds == 1,
                "DEFAULT strategies (stream=%d origin=%llu): %llu sorts, %llu rank columns, "
                "%llu hash builds",
                stream != nullptr, static_cast<unsigned long long>(origin),
                static_cast<unsigned long long>(hooks.row_sorts),
                static_cast<unsigned long long>(hooks.rank_columns),
                static_cast<unsigned long long>(hooks.equi_join_builds));
        }
      }
    }
  }
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(a);
  cugeo_geometry_cudf_table_release(b);
}

void positional_intersects(Context const& context, Executor& executor, bool stream_right,
                           std::size_t right_rows) {
  constexpr auto p = "010100000000000000000000000000000000000000";
  constexpr auto q = "0101000000000000000000f03f0000000000000000";
  constexpr auto empty = "0101000000000000000000f87f000000000000f87f";
  std::vector<char const*> const left{p, q, nullptr, empty, p, q, p, q};
  std::vector<char const*> const right{p, p, p, p, nullptr, q, empty, q};
  std::vector<std::optional<bool>> const expected{true, false, {}, false, {}, true, false, true};
  auto const total = stream_right ? right_rows : left.size();
  auto const bounds = total == 0 ? std::vector<std::size_t>{0, 0}
      : std::vector<std::size_t>{0, 0, 2, 3, total};
  positional_intersects_case(context, executor, stream_right, right_rows, left, right, expected,
                            CUGEO_GEOMETRY_CUDA_FAMILY_POINT, CUGEO_GEOMETRY_CUDA_FAMILY_POINT, bounds);
}

void positional_point_conversion(Context const& context, Executor& executor, bool points_right,
                                 bool stream_right, bool all_null, bool zero) {
  auto const wire = [](bool polygon, double x, double y) {
    std::string hex = polygon ? "01030000000100000005000000" : "0101000000";
    auto const coordinate = [&](double value) {
      std::uint64_t bits{};
      std::memcpy(&bits, &value, sizeof(bits));
      constexpr char digits[] = "0123456789abcdef";
      for (unsigned byte = 0; byte < 8; ++byte) {
        auto const v = (bits >> (byte * 8)) & 255;
        hex += digits[v >> 4]; hex += digits[v & 15];
      }
    };
    if (polygon) {
      for (auto const& [dx, dy] : {std::pair{0., 0.}, {1., 0.}, {1., 1.}, {0., 1.}, {0., 0.}}) {
        coordinate(x + dx); coordinate(y + dy);
      }
    } else { coordinate(x); coordinate(y); }
    return hex;
  };
  std::vector<std::string> point_wkb, region_wkb;
  std::vector<std::optional<bool>> expected;
  std::vector<double> const origins{0, 10, 0, 10, 0, 0, 0, 0};
  std::vector<std::optional<double>> const points{
      0.5, 10.5, 2, 10, 1e300, std::numeric_limits<double>::denorm_min(), -0., {}};
  for (std::size_t i = 0; i < origins.size(); ++i) {
    region_wkb.push_back(wire(true, origins[i], origins[i]));
    point_wkb.push_back(wire(false, points[i].value_or(0), points[i].value_or(0)));
    expected.push_back(all_null || !points[i] ? std::optional<bool>{}
        : std::optional<bool>{*points[i] >= origins[i] && *points[i] <= origins[i] + 1});
  }
  std::vector<char const*> point_rows, region_rows;
  for (std::size_t i = 0; i < origins.size(); ++i) {
    point_rows.push_back(all_null || !points[i] ? nullptr : point_wkb[i].c_str());
    region_rows.push_back(region_wkb[i].c_str());
  }
  auto const union_family = CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
  positional_intersects_case(context, executor, stream_right, zero ? 0 : origins.size(),
      points_right ? region_rows : point_rows, points_right ? point_rows : region_rows, expected,
      points_right ? CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON : union_family,
      points_right ? union_family : CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON,
      zero && stream_right ? std::vector<std::size_t>{0, 0} : std::vector<std::size_t>{0, origins.size() - 1, origins.size()});
}

// Oracle column 0 is id (native 0); oracle column k > 0 is the k-th function
// (native kRead.size() + k - 1).
CompareOptions functions_after_read(std::size_t functions, std::vector<std::size_t> approximate) {
  CompareOptions options;
  options.columns.push_back(0);
  for (std::size_t k = 0; k < functions; ++k) options.columns.push_back(kRead.size() + k);
  options.approximate = std::move(approximate);
  return options;
}

void no_order_window(Executor& executor, Tables& tables, bool streamed) {
  auto const build = [](StageProgramBuilder& b) {
    auto const input = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({trip::kId, trip::kVendor}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_WINDOW, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const output = b.window(
        input, {}, {},
        {{CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_ROWS, {}, {100, "whole_count", sb::int64(false)}, {}, 0},
         {CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER, {}, {101, "row_number", sb::int64(false)}, {}, 0}});
    b.result(output);
  };
  auto const run = execute(executor, build, trip_only(tables),
                            streamed ? &tables.chunks : nullptr);
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value(),
        "[win_no_order] status %d: %s", run.status, run.message.c_str());
  auto const& output = *run.result;
  CHECK(output.rows == oracle::kTripRows && output.columns.size() == 4,
        "[win_no_order] complete output shape");
  using Row = std::tuple<std::optional<std::int64_t>, std::optional<std::string>, std::int64_t>;
  std::vector<Row> actual, expected;
  std::vector<std::int64_t> row_numbers;
  for (std::size_t row = 0; row < oracle::kTripRows; ++row) {
    auto const& id = output.columns[0];
    auto const& vendor = output.columns[1];
    auto const& count = output.columns[2];
    auto const& row_number = output.columns[3];
    CHECK(count.valid(row), "[win_no_order] COUNT is not NULL");
    CHECK(row_number.valid(row), "[win_no_order] ROW_NUMBER is not NULL");
    row_numbers.push_back(row_number.integer(row));
    actual.emplace_back(id.valid(row) ? std::optional{id.integer(row)} : std::nullopt,
                         vendor.valid(row) ? std::optional{vendor.text(row)} : std::nullopt,
                         count.integer(row));
    expected.emplace_back(oracle::kTripId[row],
                           oracle::kTripVendor[row] != nullptr
                               ? std::optional<std::string>{oracle::kTripVendor[row]}
                               : std::nullopt,
                           static_cast<std::int64_t>(oracle::kTripRows));
  }
  std::sort(actual.begin(), actual.end());
  std::sort(expected.begin(), expected.end());
  CHECK(actual == expected, "[win_no_order] full ID/payload/whole-partition count bag");
  std::sort(row_numbers.begin(), row_numbers.end());
  for (std::size_t row = 0; row < oracle::kTripRows; ++row) {
    CHECK(row_numbers[row] == static_cast<std::int64_t>(row + 1),
          "[win_no_order] ROW_NUMBER is a permutation of 1..N");
  }
  ++g_checks;
}

struct WindowCase final {
  char const* name;
  std::function<void(StageProgramBuilder&)> build;
  std::size_t functions;
  std::vector<std::size_t> approximate;  // oracle columns (Float64 SUM/AVG)
};

// Each case, resident then streamed, is a section of its own (`win_rank`,
// `win_rank_streamed`, ...), so a sanitizer run can name one.
void window_cases(Sections& sections, Executor& ex, Tables& t) {
  std::vector<WindowCase> const cases{
      {"win_rank", build_rank, 6, {}},
      {"win_running", build_running, 15, {8, 9}},
      {"win_whole", build_whole, 9, {2}},
      {"win_rows", build_rows, 12, {2, 6}},
      {"win_range", build_range, 8, {}},
      {"win_groups", build_groups, 11, {5}},
      {"win_groups_desc", build_groups_desc, 3, {}},
      {"win_offsets", build_offsets, 10, {}},
      {"win_single", build_single, 8, {}},
      {"win_float_keys", build_float_keys, 3, {}},
      {"win_empty", build_empty, 2, {}},
      {"win_sum_overflow", [](auto& b) { build_overflow(b, false); }, 1, {}},
      {"win_sum_overflow_rows", [](auto& b) { build_overflow(b, true); }, 1, {}},
      {"win_ntile_zero", build_ntile_zero, 1, {}},
      {"win_range_offsets", build_range_offsets, 8, {2}},
      {"win_range_float_keys", build_range_float_keys, 3, {}},
      {"win_range_decimal_fractions", build_range_decimal_fractions, 5, {}},
      {"win_range_negative", build_range_negative, 1, {}},
      {"win_range_calendar", build_range_calendar, 4, {}},
  };
  for (bool const streamed : {false, true}) {
    auto* chunks = streamed ? &t.chunks : nullptr;
    auto const suffix = std::string(streamed ? "_streamed" : "");
    for (auto const& value : cases) {
      auto const name = value.name + suffix;
      sections(name.c_str(), [&] {
        compare_or_status(name, execute(ex, value.build, trip_only(t), chunks),
                          find_case(value.name),
                          functions_after_read(value.functions, value.approximate));
      });
    }
  }
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables = import_tables(context);
  {
    Executor executor{context};
    window_cases(sections, executor, tables);
    sections("win_range_dates_out_of_range", [&] {
      range_dates_out_of_range(context, executor, false);
    });
    sections("win_range_dates_out_of_range_streamed", [&] {
      range_dates_out_of_range(context, executor, true);
    });
    sections("win_no_order", [&] { no_order_window(executor, tables, false); });
    sections("win_no_order_streamed", [&] { no_order_window(executor, tables, true); });
    sections("positional_rank_join", [&] {
      for (auto const rows : {std::size_t{0}, std::size_t{5}, std::size_t{8}})
        for (auto const right : {false, true}) positional_intersects(context, executor, right, rows);
      for (auto const points_right : {true, false})
        for (auto const stream_right : {true, false})
          for (auto const all_null : {false, true})
            for (auto const zero : {false, true})
              positional_point_conversion(context, executor, points_right, stream_right, all_null, zero);
    });
  }
  sections.finish();
  release_tables(tables);
  std::cout << "Window stage: " << g_checks << " checks: PASS\n";
  return 0;
}
