// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The harness of the exact arithmetic stage tests: a table of int4, int8 and
// numeric(15,5) columns imported resident, in chunks [0,2) [2,2) [2,rows) and
// one row per chunk; `SELECT ord, <items> FROM xa [WHERE ...] ORDER BY ord`
// programs; and expectations of the same rows or the same error under every
// chunking.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"

#include "exact_arithmetic_contract.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr char const* kInput = "xa";
constexpr char const* kDomain = "xa_rows";
constexpr std::uint32_t kOrd = 1500;
constexpr std::uint32_t kA = 1501;   // int4
constexpr std::uint32_t kB = 1502;   // int4
constexpr std::uint32_t kC = 1503;   // int8
constexpr std::uint32_t kD = 1504;   // int8
constexpr std::uint32_t kP = 1505;   // numeric(15,5)
constexpr std::uint32_t kQ = 1506;   // numeric(15,5)
constexpr std::uint32_t kOutFirst = 1550;

using I32 = std::optional<std::int32_t>;
using I64 = std::optional<std::int64_t>;
constexpr auto kNull = std::nullopt;
constexpr std::int64_t kI64Min = std::numeric_limits<std::int64_t>::min();
constexpr std::int64_t kI64Max = std::numeric_limits<std::int64_t>::max();

struct Rows final {
  std::vector<I32> a, b;
  std::vector<I64> c, d, p, q;  // p, q: numeric(15,5) coefficients
  std::int64_t under_null = 0;   // every NULL row's payload (int4 columns: its low 32 bits)
  [[nodiscard]] std::size_t size() const { return a.size(); }
};

template <typename T>
inline std::vector<T> part(std::vector<T> const& values, std::size_t begin, std::size_t end) {
  return {values.begin() + static_cast<std::ptrdiff_t>(begin),
          values.begin() + static_cast<std::ptrdiff_t>(end)};
}

inline cugeo_geometry_cudf_table* import(Context const& context, Rows const& r, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<I64> ord;
  for (auto row = begin; row < end; ++row) ord.emplace_back(static_cast<std::int64_t>(row));
  table.fixed<std::int64_t>(kOrd, "ord", sb::int64(false), ord);
  auto const under_null32 = static_cast<std::int32_t>(r.under_null);
  table.fixed<std::int32_t>(kA, "a", sb::int32(true), part(r.a, begin, end), under_null32);
  table.fixed<std::int32_t>(kB, "b", sb::int32(true), part(r.b, begin, end), under_null32);
  table.fixed<std::int64_t>(kC, "c", sb::int64(true), part(r.c, begin, end), r.under_null);
  table.fixed<std::int64_t>(kD, "d", sb::int64(true), part(r.d, begin, end), r.under_null);
  table.fixed<std::int64_t>(kP, "p", sb::decimal(15, 5, true), part(r.p, begin, end), r.under_null);
  table.fixed<std::int64_t>(kQ, "q", sb::decimal(15, 5, true), part(r.q, begin, end), r.under_null);
  return table.import(kInput, kDomain);
}

inline std::uint64_t read(StageProgramBuilder& b) {
  return b.read(kInput, kDomain,
                {{kOrd, "ord", sb::int64(false)},
                 {kA, "a", sb::int32(true)},
                 {kB, "b", sb::int32(true)},
                 {kC, "c", sb::int64(true)},
                 {kD, "d", sb::int64(true)},
                 {kP, "p", sb::decimal(15, 5, true)},
                 {kQ, "q", sb::decimal(15, 5, true)}});
}

// A table resident, in chunks [0,2) [2,2) [2,rows), and one row per chunk.
struct Table final {
  cugeo_geometry_cudf_table* whole{};
  Chunks chunks;
  Chunks single;
  Table(Context const& context, Rows const& rows) {
    whole = import(context, rows, 0, rows.size());
    auto const fill = [&](Chunks& out, std::vector<std::size_t> const& bounds) {
      out.input_id = kInput;
      out.total_rows = rows.size();
      append_chunks(out, bounds, [&](std::size_t first, std::size_t last) {
        return import(context, rows, first, last);
      });
    };
    fill(chunks, {0, 2, 2, rows.size()});
    std::vector<std::size_t> each;
    for (std::size_t row = 0; row <= rows.size(); ++row) each.push_back(row);
    fill(single, each);
  }
  Table(Table const&) = delete;
  Table& operator=(Table const&) = delete;
  ~Table() {
    for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
    for (auto* chunk : single.tables) cugeo_geometry_cudf_table_release(chunk);
    cugeo_geometry_cudf_table_release(whole);
  }
};

inline std::uint64_t arith(StageProgramBuilder& b, char const* name, std::uint64_t l,
                    std::uint64_t r) {
  auto const type = b.occurrence_type(l);
  auto const detail = type.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ? "int32_int32" : "int64_int64";
  auto result = type;
  result.nullable = sb::any_nullable(b, {l, r});
  return b.call(name, detail, {l, r}, result);
}
inline std::uint64_t div(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return arith(b, "core:divide", l, r);
}
inline std::uint64_t mod(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return arith(b, "core:modulo", l, r);
}
// numeric(p1,s1) % numeric(p2,s2): numeric(min(p1-s1,p2-s2)+max(s1,s2), max(s1,s2)).
inline std::uint64_t decimal_mod(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  auto const x = b.occurrence_type(l);
  auto const y = b.occurrence_type(r);
  auto const scale = std::max(x.scale, y.scale);
  auto const precision = std::min(x.precision - x.scale, y.precision - y.scale) + scale;
  return b.call("core:modulo", "decimal_decimal", {l, r},
                sb::decimal(precision, scale, sb::any_nullable(b, {l, r})));
}
inline std::uint64_t to_numeric(StageProgramBuilder& b, std::uint64_t value) {
  return b.call("core:to_numeric", "integer_to_numeric", {value},
                sb::numeric(b.occurrence_type(value).nullable));
}
inline std::uint64_t int_literal(StageProgramBuilder& b, sb::Type type, std::int64_t value) {
  return b.literal(type, true, sb::signed_bits(value));
}
inline std::uint64_t equal(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  auto const detail = b.occurrence_type(l).logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ? "int32" : "int64";
  return sb::compare(b, "core:equal", detail, {l, r});
}

namespace sd = cugeo::geometry::cudf::detail;

// An exact arithmetic call typed as the SQL frontend types it.
inline std::uint64_t exact(StageProgramBuilder& b, char const* name, std::uint64_t l,
                    std::uint64_t r) {
  auto const x = b.occurrence_type(l);
  auto const y = b.occurrence_type(r);
  auto const overload = sd::exact_overload(*sd::exact_op(name),
                                           {x.logical, x.precision, x.scale},
                                           {y.logical, y.precision, y.scale});
  if (!overload.has_value()) throw std::logic_error("no exact overload");
  sb::Type result{overload->result.logical, overload->result.precision,
                  overload->result.scale, 0, 0, sb::any_nullable(b, {l, r})};
  return b.call(name, std::string(overload->detail), {l, r}, result);
}
inline std::uint64_t add(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return exact(b, "core:add", l, r);
}
inline std::uint64_t sub(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return exact(b, "core:subtract", l, r);
}
inline std::uint64_t mul(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return exact(b, "core:multiply", l, r);
}
inline std::uint64_t quo(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return exact(b, "core:divide", l, r);
}
inline std::uint64_t rem(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return exact(b, "core:modulo", l, r);
}
// PostgreSQL's int4/int8 to numeric cast, as Decimal(10,0) / Decimal(19,0).
inline std::uint64_t to_decimal(StageProgramBuilder& b, std::uint64_t value) {
  auto const type = b.occurrence_type(value);
  auto const decimal = *sd::exact_integer_decimal(type.logical);
  return b.call("core:to_decimal", "integer_to_decimal", {value},
                sb::decimal(decimal.precision, decimal.scale, type.nullable));
}
inline std::uint64_t decimal_literal(StageProgramBuilder& b, std::int32_t precision,
                              std::int32_t scale, std::int64_t coefficient) {
  return b.literal(sb::decimal(precision, scale, false), true, sb::signed_bits(coefficient));
}
inline std::uint64_t numeric_compare(StageProgramBuilder& b, char const* name, std::uint64_t l,
                              std::uint64_t r) {
  return sb::compare(b, name, "numeric", {l, r});
}

using Items = std::function<std::vector<std::uint64_t>(StageProgramBuilder&, std::uint64_t)>;
using Predicate = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;

// SELECT ord, <items> FROM xa [WHERE <where>] ORDER BY ord.
inline void build(StageProgramBuilder& b, Items const& items, Predicate const& where) {
  auto rows = read(b);
  if (where) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    rows = b.filter(rows, where(b, rows));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto values = items(b, rows);
  values.insert(values.begin(), b.field_in(rows, kOrd));
  std::vector<sb::FieldSpec> outputs;
  for (std::size_t i = 0; i < values.size(); ++i) {
    outputs.push_back({static_cast<std::uint32_t>(kOutFirst + i), "v" + std::to_string(i),
                       b.occurrence_type(values[i])});
  }
  auto const projected = b.project(rows, values, outputs);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(projected, {{b.field_in(projected, kOutFirst), false, false}}), outputs);
}

constexpr char const* N = "\x1e";  // a NULL cell

// Each expected column: the oracle tag of native_cell and one cell per row.
struct Column final {
  char tag;
  std::vector<char const*> cells;
};

inline void expect_rows(std::string const& check, Run const& run, std::vector<std::int64_t> const& ords,
                 std::vector<Column> const& columns) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d (%s)", check.c_str(), run.status,
        run.message.c_str());
  auto const& result = *run.result;
  CHECK(result.rows == ords.size() && result.columns.size() == columns.size() + 1,
        "[%s] shape %llu x %zu", check.c_str(), static_cast<unsigned long long>(result.rows),
        result.columns.size());
  for (std::size_t row = 0; row < ords.size(); ++row) {
    CHECK(result.columns[0].integer(row) == ords[row], "[%s] row %zu ord", check.c_str(), row);
    for (std::size_t c = 0; c < columns.size(); ++c) {
      auto const want = oracle_cell(columns[c].cells.at(row) == N ? nullptr
                                                                  : columns[c].cells[row],
                                    columns[c].tag);
      auto const got = native_cell(result.columns[c + 1], row, columns[c].tag);
      CHECK(got == want, "[%s] row %zu column %zu: %s, want %s", check.c_str(), row, c + 1,
            got.c_str(), want.c_str());
    }
  }
}

struct Suite final {
  Executor& executor;

  Run run(Table& t, Items const& items, Predicate const& where, Chunks* chunks) {
    StageProgramBuilder b;
    build(b, items, where);
    auto result = executor.run(b, {{kInput, t.whole}}, chunks);
    if (chunks != nullptr) chunks->next = 1;
    return result;
  }

  // Resident, streamed and one row per chunk: the same rows.
  void rows(std::string const& name, Table& t, Items const& items, Predicate const& where,
            std::vector<std::int64_t> const& ords, std::vector<Column> const& columns) {
    expect_rows(name, run(t, items, where, nullptr), ords, columns);
    expect_rows(name + "_streamed", run(t, items, where, &t.chunks), ords, columns);
    expect_rows(name + "_chunk1", run(t, items, where, &t.single), ords, columns);
  }

  // Resident, streamed and one row per chunk: the same error.
  void error(std::string const& name, Table& t, Items const& items, Predicate const& where,
             char const* message, cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE) {
    auto const resident = run(t, items, where, nullptr);
    expect_status(status, resident, name);
    expect_names(name, resident, message);
    auto const streamed = run(t, items, where, &t.chunks);
    expect_status(status, streamed, name + "_streamed");
    expect_names(name + "_streamed", streamed, message);
    auto const chunk1 = run(t, items, where, &t.single);
    expect_status(status, chunk1, name + "_chunk1");
    expect_names(name + "_chunk1", chunk1, message);
  }
};

}
