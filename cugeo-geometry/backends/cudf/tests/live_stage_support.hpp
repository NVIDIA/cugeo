// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "live_stage_executor.hpp"
#include "support/expect_status.hpp"
#include "fixtures/stage_oracle/pair_metric_grading.inc"

#include <array>
#include <regex>

namespace {

using cugeo::geometry::cudf::test::expect_status;


[[maybe_unused]] oracle::Case const& find_case(std::string_view name) {
  for (auto const& value : oracle::kCases) {
    if (name == value.name) return value;
  }
  for (auto const& value : oracle::kErrorParityCases) {
    if (name == value.name) return value;
  }
  CHECK(false, "no oracle case %.*s", static_cast<int>(name.size()), name.data());
  std::abort();
}

[[maybe_unused]] double parse_double(char const* text) {
  char* end{};
  auto const value = std::strtod(text, &end);
  CHECK(end != text && *end == '\0', "oracle float %s", text);
  return value;
}

__extension__ typedef unsigned __int128 Uint128;

// The text of a Decimal's two's-complement coefficient `high`:`low` at `scale`.
[[maybe_unused]] std::string format_decimal(std::uint64_t high, std::uint64_t low,
                                            std::int32_t scale) {
  auto const negative = (high >> 63) != 0;
  auto const bits = (static_cast<Uint128>(high) << 64) | low;
  auto magnitude = negative ? ~bits + 1 : bits;
  std::string digits;
  do {
    digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(magnitude % 10)));
    magnitude /= 10;
  } while (magnitude != 0);
  if (scale > 0) {
    if (digits.size() <= static_cast<std::size_t>(scale)) {
      digits.insert(0, static_cast<std::size_t>(scale) - digits.size() + 1, '0');
    }
    digits.insert(digits.size() - static_cast<std::size_t>(scale), ".");
  }
  return (negative ? "-" : "") + digits;
}

[[maybe_unused]] std::string format_decimal(std::int64_t coefficient, std::int32_t scale) {
  return format_decimal(coefficient < 0 ? ~std::uint64_t{} : 0,
                        static_cast<std::uint64_t>(coefficient), scale);
}

// The text of a Decimal cell, stored in 8 bytes up to precision 18 and in
// 16 (little-endian) above.
[[maybe_unused]] std::string decimal_cell(HostColumn const& column, std::size_t row) {
  CHECK(column.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && column.precision >= 1 && column.precision <= 38,
        "decimal cell");
  if (column.precision <= 18) return format_decimal(column.fixed<std::int64_t>(row), column.scale);
  auto const halves = column.fixed<std::array<std::uint64_t, 2>>(row);
  return format_decimal(halves[1], halves[0], column.scale);
}

// Canonical text of one native cell under an oracle type tag (NULL = "\x1e").
[[maybe_unused]] std::string native_cell(HostColumn const& column, std::size_t row,
                                         char tag) {
  if (!column.valid(row)) return "\x1e";
  switch (tag) {
    case 'i':
      return std::to_string(column.integer(row));
    case 'u':  // microseconds, like the oracle's interval epochs
    case 't': {
      auto value = column.integer(row);
      if (column.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND) value *= 1000;
      return std::to_string(value);
    }
    case 'f': {
      CHECK(column.logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, "float cell type %u", column.logical);
      auto const value = column.fixed<double>(row);
      if (std::isnan(value)) return "NaN";
      if (std::isinf(value)) return value > 0 ? "Infinity" : "-Infinity";
      char text[64];
      std::snprintf(text, sizeof(text), "%.17g", value);
      return text;
    }
    case 'b':
      CHECK(column.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, "boolean cell type %u", column.logical);
      return column.fixed<std::uint8_t>(row) != 0 ? "t" : "f";
    case 'd': return decimal_cell(column, row);
    case 'n':
      // An exact numeric: PostgreSQL's NUMERIC text, which a Decimal's
      // text at its scale equals.
      if (column.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) return decimal_cell(column, row);
      [[fallthrough]];
    case 's':
      CHECK(column.logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT || column.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
            "text cell type %u", column.logical);
      return column.text(row);
    default:
      CHECK(false, "tag %c", tag);
  }
  return {};
}

// Canonical text of one oracle cell (floats re-rendered like native_cell;
// `zero_sign` false maps -0 to 0 for group keys).
[[maybe_unused]] std::string oracle_cell(char const* cell, char tag,
                                         bool zero_sign = true) {
  if (cell == nullptr) return "\x1e";
  if (tag == 'f') {
    auto value = parse_double(cell);
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return value > 0 ? "Infinity" : "-Infinity";
    if (!zero_sign && value == 0.0) value = 0.0;
    char text[64];
    std::snprintf(text, sizeof(text), "%.17g", value);
    return text;
  }
  return cell;
}

// Both runs' results, bit for bit.
[[maybe_unused]] void same_result(std::string const& label, Run const& got, Run const& want) {
  ++g_checks;
  CHECK(got.status == CUGEO_GEOMETRY_CUDF_SUCCESS && want.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d / %d",
        label.c_str(), got.status, want.status);
  auto const& a = *got.result;
  auto const& b = *want.result;
  CHECK(a.rows == b.rows && a.columns.size() == b.columns.size(), "[%s] shape", label.c_str());
  for (std::size_t c = 0; c < a.columns.size(); ++c) {
    auto const& x = a.columns[c];
    auto const& y = b.columns[c];
    CHECK(x.values == y.values && x.offsets == y.offsets && x.chars == y.chars &&
              x.nullable == y.nullable && (!x.nullable || x.validity == y.validity),
          "[%s] column %zu differs from the unspilled run", label.c_str(), c);
  }
}

struct CompareOptions final {
  // Oracle Float64 columns compared within D7's relative 1e-12
  // (live_stage_executor_test.cpp) where both cells are finite.
  std::vector<std::size_t> approximate{};
  // Oracle Float64 key columns whose -0 equals +0 (grouping identity).
  std::vector<std::size_t> signless_zero{};
  // Oracle columns to compare (default: all, same positions); maps oracle
  // column c to native column columns[c] (kSkip: not compared).
  std::vector<std::size_t> columns{};
  // Oracle columns that hold a distance or a value derived from distances,
  // compared within the distance band of
  // backends/cuda/contracts/distance-pairs.md, 2^-45 * S + 2^-510
  // with S = `scale`, where both cells are finite; one also in `approximate`
  // (an AVG of distances) adds D7's tolerance for its fold. An unordered
  // result pairs rows in the order of their other cells, then of the values
  // of these and of `approximate`.
  std::vector<std::size_t> distances{};
  // S: at least the largest finite coordinate magnitude of each pair whose
  // distance a column of `distances` derives from.
  double scale{};
  // A whole-input diagnostic may name either evaluated incompatible pair.
  bool unordered_operand_srid_labels = false;
  bool reverse_operand_srid_labels = false;
  // A collect diagnostic's two incompatible labels have unspecified order.
  bool unordered_collect_srid_labels = false;
  // Finite point-pair metrics: contracts/point-pair-metric.md. Zero signs,
  // NULL and nonfinite classifications remain exact.
  std::vector<std::size_t> metrics{};
};
constexpr std::size_t kSkip = std::numeric_limits<std::size_t>::max();

[[maybe_unused]] bool listed(std::vector<std::size_t> const& set, std::size_t c) {
  return std::find(set.begin(), set.end(), c) != set.end();
}

// Whether `options` compares oracle Float64 column `c` within a tolerance.
[[maybe_unused]] bool tolerant(CompareOptions const& options, std::size_t c) {
  return listed(options.distances, c) || listed(options.approximate, c) ||
         listed(options.metrics, c);
}

// Whether the finite native value `got` agrees with the finite oracle value
// `want` in oracle column `c`: the point-pair metric band, the distance
// band plus D7's SUM/AVG band, or exact equality, as selected by `options`.
[[maybe_unused]] bool float_agrees(CompareOptions const& options, std::size_t c, double want,
                                   double got) {
  if (listed(options.metrics, c)) {
    if (want == 0 || got == 0)
      return got == want && std::signbit(got) == std::signbit(want);
    return got > 0 && want > 0 &&
           std::fabs(got - want) <= 1e-14 * std::max(1.0, std::fabs(want));
  }
  double tolerance = 0;
  if (listed(options.distances, c)) {
    tolerance += std::ldexp(options.scale, -45) + std::ldexp(1.0, -510);
  }
  if (listed(options.approximate, c)) tolerance += 1e-12 * std::max(1.0, std::fabs(want));
  return std::fabs(got - want) <= tolerance;
}

// Whether native `column` row `row` equals oracle `cell` of type `tag` in
// oracle column `c` of an ordered compare under `options`.
[[maybe_unused]] bool cell_agrees(CompareOptions const& options, std::size_t c, char tag,
                                  char const* cell, HostColumn const& column, std::size_t row) {
  auto const got = native_cell(column, row, tag);
  if (cell != nullptr && got != "\x1e" && tag == 'f' && tolerant(options, c)) {
    auto const want = parse_double(cell);
    auto const value = column.fixed<double>(row);
    if (std::isfinite(want) && std::isfinite(value)) return float_agrees(options, c, want, value);
    return got == oracle_cell(cell, 'f');
  }
  auto const signless = listed(options.signless_zero, c);
  if (got != oracle_cell(cell, tag, !signless)) return false;
  // Zero signs are compared; PostgreSQL has one NaN, so a NaN's sign bit is not.
  return tag != 'f' || cell == nullptr || signless || std::isnan(parse_double(cell)) ||
         std::signbit(parse_double(cell)) == std::signbit(column.fixed<double>(row));
}

// Complete independent population: match identities/values, then check actual
// SQL keys and prove no omitted row must precede the returned LIMIT boundary.
[[maybe_unused]] bool metric_rows_agree(oracle::MetricReference const& reference,
                                        std::vector<std::vector<std::string>> const& rows) {
  auto const width = std::strlen(reference.types);
  auto const cell = [&](std::size_t r, std::size_t c) {
    return oracle_cell(reference.cells[r * width + c], reference.types[c]);
  };
  auto const minimum = [&](std::size_t r, std::size_t c) {
    return reference.minimum_magnitudes == nullptr ? 0.0 : reference.minimum_magnitudes[r * width + c];
  };
  auto const order = [&](auto const& a, auto const& b) {
    for (std::size_t k = 0; k < reference.key_count; ++k) {
      auto const [c, descending, nulls_first] = reference.keys[k];
      auto const& x = a[c];
      auto const& y = b[c];
      if (x == "\x1e" || y == "\x1e") {
        if (x == y) continue;
        return (x == "\x1e") == nulls_first ? -1 : 1;
      }
      int comparison{};
      if (reference.types[c] == 'f') {
        auto const vx = parse_double(x.c_str()), vy = parse_double(y.c_str());
        comparison = std::isnan(vx) ? (std::isnan(vy) ? 0 : 1)
                     : std::isnan(vy) ? -1 : (vx > vy) - (vx < vy);
      } else {
        // The metric corpus uses Int64 and fixed-scale Decimal(15,5) keys.
        auto coefficient = [](std::string text) {
          std::erase(text, '.');
          return std::stoll(text);
        };
        auto const vx = coefficient(x), vy = coefficient(y);
        comparison = (vx > vy) - (vx < vy);
      }
      if (comparison) return descending ? -comparison : comparison;
    }
    return 0;
  };
  std::vector<bool> used(reference.rows, false);
  for (std::size_t r = 0; r < rows.size(); ++r) {
    auto const& row = rows[r];
    if (row.size() != width || (r && order(rows[r - 1], row) > 0)) return false;
    std::size_t identity{};
    while (identity < reference.rows && row[0] != cell(identity, 0)) ++identity;
    if (identity == reference.rows || used[identity]) return false;
    used[identity] = true;
    for (std::size_t c = 0; c < width; ++c) {
      auto const expected = cell(identity, c);
      auto const error = reference.errors[identity * width + c];
      if (error <= 0 || row[c] == "\x1e" || expected == "\x1e" || reference.types[c] != 'f') {
        if (row[c] != expected) return false;
        continue;
      }
      auto const got = parse_double(row[c].c_str()), want = parse_double(expected.c_str());
      if (!std::isfinite(got) || !std::isfinite(want)) {
        if (row[c] != expected) return false;
      } else {
        if (std::fabs(got - want) > error || std::fabs(got) < minimum(identity, c)) return false;
        if (reference.signed_columns[c] &&
            ((got == 0) != (want == 0) || std::signbit(got) != std::signbit(want))) return false;
      }
    }
  }
  if (rows.empty()) return true;
  for (std::size_t r = 0; r < reference.rows; ++r) {
    if (used[r]) continue;
    std::vector<std::string> worst;
    for (std::size_t c = 0; c < width; ++c) worst.push_back(cell(r, c));
    for (std::size_t k = 0; k < reference.key_count; ++k) {
      auto const [c, descending, nulls_first] = reference.keys[k];
      static_cast<void>(nulls_first);
      auto const error = reference.errors[r * width + c];
      if (error <= 0 || worst[c] == "\x1e") continue;
      auto const want = parse_double(worst[c].c_str());
      if (!std::isfinite(want)) continue;
      double value = std::nextafter(want + (descending ? -error : error),
          descending ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity());
      if (reference.signed_columns[c]) {
        if (want > 0) value = std::max({std::numeric_limits<double>::denorm_min(), minimum(r, c), value});
        if (want < 0) value = std::min({-std::numeric_limits<double>::denorm_min(), -minimum(r, c), value});
      }
      value = std::clamp(value, -std::numeric_limits<double>::max(), std::numeric_limits<double>::max());
      char text[64];
      std::snprintf(text, sizeof(text), "%.17g", value);
      worst[c] = text;
    }
    if (order(worst, rows.back()) < 0) return false;
  }
  return true;
}

[[maybe_unused]] void check_metric_comparison() {
  CompareOptions const raw{.metrics = {0}};
  CHECK(float_agrees(raw, 0, 5, std::nextafter(5., 6.)), "raw metric finite band");
  CHECK(!float_agrees({}, 0, 5, std::nextafter(5., 6.)), "untagged floats stay exact");
  CHECK(!float_agrees(raw, 0, 0, 1e-300) && !float_agrees(raw, 0, 1e-300, 0),
        "raw zero classification");
  CHECK(!float_agrees(raw, 0, 0, -0.0), "raw zero sign");
  CHECK(!float_agrees(raw, 0, 1e-200, -1e-200), "positive raw metric sign");
  // Axis-aligned norms 1, 1, 2; exact reported distance 2; ratios 2, 2, 1.
  char const* const cells[]{"1", "2.00000", "1", "2", "2", "2.00000", "1", "2",
                            "3", "2.00000", "2", "1"};
  double const errors[]{-1, -1, 1e-14, 3e-14, -1, -1, 1e-14, 3e-14,
                        -1, -1, 2e-14, 2e-14};
  oracle::MetricOrderKey const keys[]{{3, true, false}, {1, true, true}, {0, false, false}};
  bool const signs[]{false, false, true, true};
  oracle::MetricReference const reference{"control", "idff", 3, cells, errors, keys, 3, signs, nullptr};
  std::vector<std::vector<std::string>> rows{{"1", "2.00000", "1", "2"},
                                            {"2", "2.00000", "1", "2"},
                                            {"3", "2.00000", "2", "1"}};
  CHECK(metric_rows_agree(reference, rows), "metric reference population");
  auto changed = rows;
  changed[0][2] = "1.01";
  CHECK(!metric_rows_agree(reference, changed), "metric bound must reject wrong values");
  changed = {rows[1], rows[0], rows[2]};
  CHECK(!metric_rows_agree(reference, changed), "actual exact tie-breaker order");
  changed[0][3] = "2.0000000000000004";
  CHECK(metric_rows_agree(reference, changed), "within-bound computed key crossing");
  CHECK(metric_rows_agree(reference, {changed[0]}), "supported LIMIT boundary crossing");
  CHECK(!metric_rows_agree(reference, {rows[2]}), "LIMIT must retain required prefix");
  CHECK(!metric_rows_agree(reference, {rows[0], rows[0]}), "metric multiplicity");
  char const* const zero_cells[]{"1", "0"};
  double const cancellation_errors[]{-1, 1e-13};
  oracle::MetricOrderKey const zero_keys[]{{0, false, false}};
  bool const zero_signs[]{false, false};
  oracle::MetricReference cancellation{"cancellation", "if", 1, zero_cells,
                                       cancellation_errors, zero_keys, 1, zero_signs, nullptr};
  CHECK(metric_rows_agree(cancellation, {{"1", "5e-14"}}), "propagated cancellation");
  CHECK(!metric_rows_agree(cancellation, {{"1", "2e-13"}}), "cancellation bound");
  // Exact numerator 2 and denominator in (0, 2] give quotient in [1, +inf).
  char const* const quotient_cells[]{"1", "2e20", "2", "0.5"};
  double const quotient_errors[]{-1, INFINITY, -1, 1e-15};
  double const quotient_minima[]{0, 1, 0, 0};
  bool const quotient_signs[]{false, true};
  oracle::MetricOrderKey quotient_keys[]{{1, true, false}, {0, false, false}};
  oracle::MetricReference quotient{"quotient", "if", 2, quotient_cells,
      quotient_errors, quotient_keys, 2, quotient_signs, quotient_minima};
  CHECK(metric_rows_agree(quotient, {{"1", "1"}, {"2", "0.5"}}), "one-sided endpoint");
  CHECK(!metric_rows_agree(quotient, {{"2", "0.5"}, {"1", "1e-300"}}), "quotient floor");
  CHECK(!metric_rows_agree(quotient, {{"2", "0.5"}}), "one-sided required prefix");
  char const* const negative_cells[]{"1", "-2e20", "2", "-0.5"};
  quotient.cells = negative_cells;
  quotient_keys[0].descending = false;
  CHECK(metric_rows_agree(quotient, {{"1", "-1"}, {"2", "-0.5"}}), "negative ASC endpoint");
  CHECK(!metric_rows_agree(quotient, {{"2", "-0.5"}, {"1", "-1e-300"}}), "negative quotient floor");
  CHECK(!metric_rows_agree(quotient, {{"2", "-0.5"}}), "negative ASC required prefix");
  double const exact_errors[]{-1, 0};
  cancellation.errors = exact_errors;
  CHECK(!metric_rows_agree(cancellation, {{"1", "1e-300"}}), "raw zero remains exact");
}

[[maybe_unused]] void compare_case(std::string_view check, Run const& run,
                                   oracle::Case const& expected,
                                   CompareOptions const& options = {}) {
  static bool const controlled = (check_metric_comparison(), true);
  static_cast<void>(controlled);
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%.*s] status %d: %s", static_cast<int>(check.size()),
        check.data(), run.status, run.message.c_str());
  auto const& host = *run.result;
  auto const width = std::strlen(expected.types);
  std::vector<std::size_t> map = options.columns;
  if (map.empty()) {
    for (std::size_t c = 0; c < width; ++c) map.push_back(c);
    CHECK(host.columns.size() == width, "[%.*s] %zu columns, oracle %zu",
          static_cast<int>(check.size()), check.data(), host.columns.size(), width);
  }
  CHECK(host.rows == expected.rows, "[%.*s] %llu rows, oracle %zu",
        static_cast<int>(check.size()), check.data(),
        static_cast<unsigned long long>(host.rows), expected.rows);
  CHECK(options.distances.empty() || (std::isfinite(options.scale) && options.scale > 0),
        "[%.*s] distance columns without S", static_cast<int>(check.size()), check.data());
  for (auto const& reference : oracle::kMetricReferences) {
    if (expected.name != std::string_view(reference.name)) continue;
    std::vector<std::vector<std::string>> rows;
    for (std::size_t r = 0; r < host.rows; ++r) {
      std::vector<std::string> row;
      for (std::size_t c = 0; c < width; ++c) {
        CHECK(map[c] != kSkip, "metric grading requires all output columns");
        row.push_back(native_cell(host.columns.at(map[c]), r, expected.types[c]));
      }
      rows.push_back(std::move(row));
    }
    CHECK(metric_rows_agree(reference, rows), "[%.*s] metric values, actual-key order or LIMIT boundary",
          static_cast<int>(check.size()), check.data());
    return;
  }
  if (expected.ordered) {
    for (std::size_t r = 0; r < expected.rows; ++r) {
      for (std::size_t c = 0; c < width; ++c) {
        if (map[c] == kSkip) continue;
        auto const* cell = expected.cells[r * width + c];
        auto const& column = host.columns.at(map[c]);
        auto const tag = expected.types[c];
        auto const got = native_cell(column, r, tag);
        auto const ok = cell_agrees(options, c, tag, cell, column, r);
        if (!ok) {
          for (std::size_t row = 0; row < std::min<std::size_t>(expected.rows, 16); ++row) {
            std::fprintf(stderr, "[%.*s] full row %zu:", static_cast<int>(check.size()),
                         check.data(), row);
            for (std::size_t col = 0; col < width; ++col) {
              if (map[col] == kSkip) continue;
              auto const actual = native_cell(host.columns.at(map[col]), row, expected.types[col]);
              auto const* wanted = expected.cells[row * width + col];
              std::fprintf(stderr, " [%s | %s]", actual == "\x1e" ? "NULL" : actual.c_str(),
                           wanted == nullptr ? "NULL" : wanted);
            }
            std::fprintf(stderr, "\n");
          }
        }
        CHECK(ok, "[%.*s] row %zu col %zu: native %s, oracle %s",
              static_cast<int>(check.size()), check.data(), r, c, got.c_str(),
              cell == nullptr ? "NULL" : cell);
      }
    }
    return;
  }
  // A row's exact cells, with '\x1d' standing for each finite cell of a
  // tolerant column, and those cells' columns and values.
  using Row = std::pair<std::string, std::vector<std::pair<std::size_t, double>>>;
  std::vector<Row> native_rows;
  std::vector<Row> oracle_rows;
  auto const add = [](Row& row, std::string text, std::size_t c, double value, bool tolerant) {
    if (tolerant && std::isfinite(value)) {
      row.first += "\x1d\x1f";
      row.second.emplace_back(c, value);
    } else {
      row.first += std::move(text) + '\x1f';
    }
  };
  for (std::size_t r = 0; r < expected.rows; ++r) {
    Row native_row;
    Row oracle_row;
    for (std::size_t c = 0; c < width; ++c) {
      if (map[c] == kSkip) continue;
      auto const tag = expected.types[c];
      auto const signless = listed(options.signless_zero, c);
      auto const approximate = tag == 'f' && tolerant(options, c);
      auto const& column = host.columns.at(map[c]);
      auto const* cell = expected.cells[r * width + c];
      auto native = native_cell(column, r, tag);
      if (signless && native == "-0") native = "0";
      auto const native_value = approximate && native != "\x1e" ? column.fixed<double>(r) : NAN;
      add(native_row, std::move(native), c, native_value, approximate);
      auto const oracle_value = approximate && cell != nullptr ? parse_double(cell) : NAN;
      add(oracle_row, oracle_cell(cell, tag, !signless), c, oracle_value, approximate);
    }
    native_rows.push_back(std::move(native_row));
    oracle_rows.push_back(std::move(oracle_row));
  }
  std::sort(native_rows.begin(), native_rows.end());
  std::sort(oracle_rows.begin(), oracle_rows.end());
  auto const text = [](Row const& row) {
    auto out = row.first;
    for (auto const& entry : row.second) {
      char cell[64];
      std::snprintf(cell, sizeof(cell), " %.17g", entry.second);
      out += cell;
    }
    return out;
  };
  for (std::size_t r = 0; r < native_rows.size(); ++r) {
    auto const& [native_exact, native_values] = native_rows[r];
    auto const& [oracle_exact, oracle_values] = oracle_rows[r];
    auto ok = native_exact == oracle_exact && native_values.size() == oracle_values.size();
    for (std::size_t v = 0; ok && v < native_values.size(); ++v) {
      ok = native_values[v].first == oracle_values[v].first &&
           float_agrees(options, oracle_values[v].first, oracle_values[v].second,
                        native_values[v].second);
    }
    CHECK(ok, "[%.*s] multiset row %zu: native %s oracle %s", static_cast<int>(check.size()),
          check.data(), r, text(native_rows[r]).c_str(), text(oracle_rows[r]).c_str());
  }
}

// Checks that the diagnostic of `run` contains `part`, where the contract
// requires it to name a stage, operation or reason; a null `part` checks
// nothing.
[[maybe_unused]] void expect_names(std::string_view check, Run const& run, char const* part) {
  if (part == nullptr) return;
  ++g_checks;
  CHECK(run.message.find(part) != std::string::npos, "[%.*s] message %s",
        static_cast<int>(check.size()), check.data(), run.message.c_str());
}

[[maybe_unused]] cugeo_geometry_cudf_status oracle_status(std::string_view status) {
  if (status == "CUGEO_GEOMETRY_CUDF_SUCCESS") return CUGEO_GEOMETRY_CUDF_SUCCESS;
  cugeo_geometry_cudf_status want{};
  if (status == "CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED") {
    want = CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  } else if (status == "CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE") {
    want = CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE;
  } else if (status == "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO") {
    want = CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO;
  } else if (status == "CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE") {
    want = CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE;
  } else if (status == "CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS") {
    want = CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS;
  } else if (status == "CUGEO_GEOMETRY_CUDF_MIXED_SRID") {
    want = CUGEO_GEOMETRY_CUDF_MIXED_SRID;
  } else if (status == "CUGEO_GEOMETRY_CUDF_INVALID_WKB") {
    want = CUGEO_GEOMETRY_CUDF_INVALID_WKB;
  } else if (status == "CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION") {
    want = CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION;
  } else if (status == "CUGEO_GEOMETRY_CUDF_INVALID_NTILE_ARGUMENT") {
    want = CUGEO_GEOMETRY_CUDF_INVALID_NTILE_ARGUMENT;
  } else if (status == "CUGEO_GEOMETRY_CUDF_INVALID_PRECEDING_OR_FOLLOWING_SIZE") {
    want = CUGEO_GEOMETRY_CUDF_INVALID_PRECEDING_OR_FOLLOWING_SIZE;
  } else if (status == "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE") {
    want = CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE;
  } else if (status == "CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH") {
    want = CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH;
  } else {
    CHECK(false, "unknown oracle status %.*s", static_cast<int>(status.size()), status.data());
  }
  return want;
}

inline bool matches_operand_srid_diagnostic(std::string const& actual,
                                             std::string const& expected, bool reversed = false) {
  constexpr std::string_view marker = "Operation on mixed SRID geometries";
  auto const prefix_end = expected.find(marker);
  if (prefix_end == std::string::npos || prefix_end == 0) return false;
  auto const prefix = expected.substr(0, prefix_end);
  std::string sdk_prefix;
  if (prefix == "covers: ") sdk_prefix = "ST_Covers: ";
  else if (prefix == "coveredby: ") sdk_prefix = "ST_CoveredBy: ";
  auto const native_prefix = sdk_prefix.empty() ? std::string::npos
      : actual.find(sdk_prefix + std::string{marker});
  if (actual.find(prefix + std::string{marker}) == std::string::npos &&
      native_prefix == std::string::npos) return false;
  auto const items = [](std::string const& text) {
    static std::regex const pair{R"(\(([A-Za-z]+), ([0-9]+)\))"};
    std::vector<std::pair<std::string, std::string>> values;
    for (auto i = std::sregex_iterator(text.begin(), text.end(), pair);
         i != std::sregex_iterator{}; ++i)
      values.emplace_back((*i)[1].str(), (*i)[2].str());
    return values;
  };
  auto wanted = items(expected);
  if (reversed) std::reverse(wanted.begin(), wanted.end());
  if (wanted.size() != 2 || wanted[0].second == wanted[1].second) return false;
  auto const got = items(actual);
  if (!got.empty()) return got == wanted;
  // Region-pair Covers/CoveredBy names its operation and numeric labels
  // without families. Other diagnostic forms still require family/label pairs.
  if (native_prefix == std::string::npos) return false;
  static std::regex const label{R"(\(([0-9]+)\))"};
  auto const tail = actual.substr(native_prefix + sdk_prefix.size() + marker.size());
  std::vector<std::string> labels;
  for (auto i = std::sregex_iterator(tail.begin(), tail.end(), label);
       i != std::sregex_iterator{}; ++i) labels.push_back((*i)[1].str());
  std::vector<std::string> expected_labels{wanted[0].second, wanted[1].second};
  return labels == expected_labels;
}

[[maybe_unused]] char const* error_message(std::string_view name) {
  char const* message = nullptr;
  std::size_t matches = 0;
  auto const search = [&](auto const& entries) {
    for (auto const& entry : entries) {
      if (entry.name != nullptr && name == entry.name) {
        ++matches;
        message = entry.message;
      }
    }
  };
  search(oracle::kErrorMessages);
  if (matches == 0) search(oracle::kErrorParityMessages);
  CHECK(matches == 1 && message != nullptr && message[0] != '\0',
        "missing, duplicate or empty reference diagnostic: %.*s", static_cast<int>(name.size()), name.data());
  return message;
}

[[maybe_unused]] void compare_or_status(std::string_view check, Run const& run,
                                        oracle::Case const& expected,
                                        CompareOptions const& options = {}) {
  auto const want = oracle_status(expected.status);
  if (want == CUGEO_GEOMETRY_CUDF_SUCCESS) {
    if (run.status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      for (auto const* entry = oracle::kDeliveryErrors; entry->name != nullptr; ++entry) {
        if (std::string_view{entry->name} == expected.name &&
            run.status == oracle_status(entry->status)) {
          expect_status(oracle_status(entry->status), run, check);
          expect_names(check, run, entry->message);
          return;
        }
      }
    }
    compare_case(check, run, expected, options);
    return;
  }
  char const* message = nullptr;
  if (want == CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS || want == CUGEO_GEOMETRY_CUDF_MIXED_SRID) {
    message = error_message(expected.name);
  }
  expect_status(want, run, check);
  if (options.unordered_collect_srid_labels && want == CUGEO_GEOMETRY_CUDF_MIXED_SRID) {
    constexpr std::string_view prefix =
        "LWGEOM_collect_garray: Operation on mixed SRID geometries Point ";
    auto const expected_message = message ? std::string_view{message} : std::string_view{};
    auto const separator = expected_message.find(" != ", prefix.size());
    bool valid = expected_message.starts_with(prefix) && separator != std::string_view::npos;
    auto const left = valid ? expected_message.substr(prefix.size(), separator - prefix.size())
                            : std::string_view{};
    auto const right = valid ? expected_message.substr(separator + 4) : std::string_view{};
    auto const numeric = [](std::string_view label) {
      return !label.empty() && label.find_first_not_of("0123456789") == std::string_view::npos;
    };
    valid = valid && numeric(left) && numeric(right) && left != right;
    CHECK(valid, "[%.*s] missing or malformed collect SRID oracle diagnostic",
          static_cast<int>(check.size()), check.data());
    ++g_checks;
    if (valid) {
      auto const reversed = std::string{prefix} + std::string{right} + " != " + std::string{left};
      CHECK(run.message.find(expected_message) != std::string::npos ||
                run.message.find(reversed) != std::string::npos,
            "[%.*s] message %s", static_cast<int>(check.size()), check.data(), run.message.c_str());
      ++g_checks;
    }
  } else if (options.unordered_operand_srid_labels && want == CUGEO_GEOMETRY_CUDF_MIXED_SRID &&
             message != nullptr && std::strstr(message, "(") != nullptr) {
    ++g_checks;
    CHECK(matches_operand_srid_diagnostic(run.message, message, options.reverse_operand_srid_labels),
          "[%.*s] missing spatial operand families or incompatible labels: %s",
          static_cast<int>(check.size()), check.data(), run.message.c_str());
  } else {
    expect_names(check, run, message);
  }
}

// Canonical bytes of one result row (type, validity and exact cell bytes).
[[maybe_unused]] std::string row_bytes(HostResult const& result, std::size_t row) {
  std::string out;
  for (auto const& column : result.columns) {
    out += std::to_string(column.logical) + (column.nullable ? "n" : "v");
    if (!column.valid(row)) {
      out += "\x1e\x1f";
      continue;
    }
    if (column.logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT || column.logical == CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC) {
      out += column.text(row);
    } else {
      auto const width = column.values.size() / result.rows;
      out.append(reinterpret_cast<char const*>(column.values.data() + row * width), width);
    }
    out += '\x1f';
  }
  return out;
}

// Two successful results are identical: row for row when `ordered`, else as
// multisets (an unsorted grouped aggregate's group order is unspecified).
[[maybe_unused]] void expect_same(std::string_view check, Run const& a, Run const& b,
                                  bool ordered) {
  ++g_checks;
  CHECK(a.status == CUGEO_GEOMETRY_CUDF_SUCCESS && b.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%.*s] statuses %d/%d: %s %s",
        static_cast<int>(check.size()), check.data(), a.status, b.status, a.message.c_str(),
        b.message.c_str());
  auto const& x = *a.result;
  auto const& y = *b.result;
  CHECK(x.rows == y.rows && x.columns.size() == y.columns.size(), "[%.*s] shape %llu/%llu",
        static_cast<int>(check.size()), check.data(), static_cast<unsigned long long>(x.rows),
        static_cast<unsigned long long>(y.rows));
  std::vector<std::string> left;
  std::vector<std::string> right;
  for (std::size_t r = 0; r < x.rows; ++r) {
    left.push_back(row_bytes(x, r));
    right.push_back(row_bytes(y, r));
  }
  if (!ordered) {
    std::sort(left.begin(), left.end());
    std::sort(right.begin(), right.end());
  }
  for (std::size_t r = 0; r < left.size(); ++r) {
    CHECK(left[r] == right[r], "[%.*s] row %zu differs", static_cast<int>(check.size()),
          check.data(), r);
  }
}

// In-process fault injection at the cuda-provider calls a program
// reaches. The call count is NOT deterministic: the SDK pair cursor reserves
// page slots with warp-aggregated atomics, so how many pairs land in each
// page, and whether an extra empty advance/inspect round happens, depend on
// scheduling (one program was observed at 130, 132 and 135 calls). So
// `run(n)` executes with the Nth call failing (UINT64_MAX: counted, never
// fired) and returns the run with the calls it made, and:
// - an injected run either fails with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED AT call n, or
//   made fewer than n calls (the point was not reached in that run), or
//   reports the failure `absorbed` (an optional step, such as a state
//   reduction, gave way to it), and is then exact like any clean run;
// - after each injection nothing leaks (`leaked`: provider bytes above the
//   baseline), and a clean run on the same context is exact (`exact` checks
//   a successful run).
// Every call (the default): each call number from 1 to the largest count
// any clean run reached, with a clean run after each injection.
// CUGEO_GEOMETRY_CUDF_TEST_FAULT_CALLS=sampled: calls 1-8, the last call of the
// counting run, and at most 24 calls between them at an even stride from a
// seeded offset (CUGEO_GEOMETRY_CUDF_TEST_FAULT_SEED, else a hash of `name`), with
// a clean run after every 8th injection and after the last.
// Returns the number of injected failures, which with the absorbed ones must
// cover every injected call among the first `min_calls`.
// `calls` restricts the injections to one of `parts` interleaved shares
// (call n with (n - 1) % parts == part; sampled, every parts-th sampled
// call), so a long program's injections can run as several processes that
// together inject every call.
struct FaultRun final {
  Run run;
  std::uint64_t calls{};
  // Nonzero when the run gave way to an injected failure and went on.
  std::uint64_t absorbed{};
};

struct FaultCalls final {
  std::uint64_t part{};
  std::uint64_t parts{1};
};

// The sampled call numbers of a program that made `reached` calls.
[[maybe_unused]] std::vector<std::uint64_t> sampled_fault_calls(std::uint64_t reached,
                                                                 std::uint64_t seed) {
  constexpr std::uint64_t kLeading = 8;
  constexpr std::uint64_t kStrided = 24;
  std::vector<std::uint64_t> out;
  for (std::uint64_t n = 1; n <= std::min(reached, kLeading); ++n) out.push_back(n);
  if (reached <= kLeading) return out;
  auto const interior = reached - kLeading - 1;  // calls kLeading + 1 .. reached - 1
  auto const stride = std::max<std::uint64_t>(1, interior / kStrided);
  for (std::uint64_t i = 0, n = kLeading + 1 + seed % stride;
       i < kStrided && n < reached; ++i, n += stride) {
    out.push_back(n);
  }
  out.push_back(reached);
  return out;
}

[[maybe_unused]] std::uint64_t inject_every_spatial_call(
    std::string const& name, std::uint64_t min_calls,
    std::function<FaultRun(std::uint64_t)> const& run,
    std::function<void(std::string const&, Run const&)> const& exact,
    std::function<std::int64_t()> const& leaked, FaultCalls calls = {}) {
  CHECK(calls.parts != 0 && calls.part < calls.parts, "[%s] fault share %llu of %llu",
        name.c_str(), static_cast<unsigned long long>(calls.part),
        static_cast<unsigned long long>(calls.parts));
  constexpr auto kCountOnly = std::numeric_limits<std::uint64_t>::max();
  auto const* mode = std::getenv("CUGEO_GEOMETRY_CUDF_TEST_FAULT_CALLS");
  auto const sampled = mode != nullptr && std::string_view{mode} == "sampled";
  CHECK(mode == nullptr || sampled, "CUGEO_GEOMETRY_CUDF_TEST_FAULT_CALLS=%s (want sampled)", mode);
  auto const first = run(kCountOnly);
  exact(name, first.run);
  auto reached = first.calls;
  CHECK(reached >= min_calls, "[%s] %llu spatial calls", name.c_str(),
        static_cast<unsigned long long>(reached));
  std::uint64_t failures = 0;
  std::uint64_t absorbed = 0;
  std::uint64_t unreached = 0;
  std::uint64_t required = 0;
  auto const clean = [&](std::string const& label) {
    auto const again = run(kCountOnly);
    exact(label + " then clean", again.run);
    reached = std::max(reached, again.calls);
  };
  auto const inject = [&](std::uint64_t n) {
    auto const label = name + " fault " + std::to_string(n);
    if (n <= min_calls) ++required;
    auto const injected = run(n);
    ++g_checks;
    if (injected.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && injected.calls >= n) {
      CHECK(injected.absorbed != 0, "[%s] succeeded after %llu calls", label.c_str(),
            static_cast<unsigned long long>(injected.calls));
      exact(label + " (absorbed)", injected.run);
      ++absorbed;
    } else if (injected.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      exact(label + " (not reached)", injected.run);
      ++unreached;
    } else {
      CHECK(injected.run.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED && injected.calls == n,
            "[%s] status %d after %llu calls: %s", label.c_str(), injected.run.status,
            static_cast<unsigned long long>(injected.calls), injected.run.message.c_str());
      ++failures;
    }
    CHECK(leaked() == 0, "[%s] leaked %lld bytes", label.c_str(),
          static_cast<long long>(leaked()));
    return label;
  };
  std::uint64_t seed = 0;
  std::uint64_t injected = 0;
  if (sampled) {
    if (auto const* text = std::getenv("CUGEO_GEOMETRY_CUDF_TEST_FAULT_SEED")) {
      seed = std::strtoull(text, nullptr, 10);
    } else {
      seed = 14695981039346656037ull;  // FNV-1a
      for (auto const c : name) seed = (seed ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    }
    auto const picks = sampled_fault_calls(reached, seed);
    std::string label;
    for (std::size_t i = calls.part; i < picks.size(); i += calls.parts) {
      label = inject(picks[i]);
      if (++injected % 8 == 0) clean(label);
    }
    if (injected % 8 != 0) clean(label);
  } else {
    for (std::uint64_t n = 1; n <= reached; ++n) {
      if ((n - 1) % calls.parts != calls.part) continue;
      clean(inject(n));
      ++injected;
    }
  }
  CHECK(failures + absorbed >= required, "[%s] %llu injected failures, %llu absorbed",
        name.c_str(), static_cast<unsigned long long>(failures),
        static_cast<unsigned long long>(absorbed));
  std::fprintf(stderr,
               "[%s] %llu spatial calls reached, %llu injected (%s, seed %llu), %llu failures, "
               "%llu absorbed, %llu unreached\n",
               name.c_str(), static_cast<unsigned long long>(reached),
               static_cast<unsigned long long>(injected), sampled ? "sampled" : "every call",
               static_cast<unsigned long long>(seed), static_cast<unsigned long long>(failures),
               static_cast<unsigned long long>(absorbed),
               static_cast<unsigned long long>(unreached));
  return failures;
}

}
