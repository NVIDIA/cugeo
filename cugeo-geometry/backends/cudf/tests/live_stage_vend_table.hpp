// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// The stage oracle's `vend` table (fixtures/stage_oracle/oracle_join_cases.py:
// duplicate Text, Int32 and Int64 keys, NULL keys of each type, a key no trip
// row has), the equi-join tests' build side: its native import and a Read of
// all its columns.

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-variable"

namespace {

constexpr char const* kVend = "vend";
constexpr char const* kVendRows = "vend_rows";
constexpr std::uint32_t kVendVendor = 700;
constexpr std::uint32_t kVendCode = 701;
constexpr std::uint32_t kVendId64 = 702;
constexpr std::uint32_t kVendLabel = 703;

std::vector<char const*> strings(char const* const* values, std::size_t rows) {
  return {values, values + rows};
}

cugeo_geometry_cudf_table* import_vend(Context const& context) {
  TableImport table(context, oracle::kVendRows);
  table.text(kVendVendor, "vendor", sb::text(true), strings(oracle::kVendVendor, oracle::kVendRows));
  table.fixed<std::int32_t>(kVendCode, "code", sb::int32(true),
                            {std::begin(oracle::kVendCode), std::end(oracle::kVendCode)});
  table.fixed<std::int64_t>(kVendId64, "id64", sb::int64(true),
                            {std::begin(oracle::kVendId64), std::end(oracle::kVendId64)});
  table.text(kVendLabel, "label", sb::text(false), strings(oracle::kVendLabel, oracle::kVendRows));
  return table.import(kVend, kVendRows);
}

std::uint64_t vend_read(StageProgramBuilder& b) {
  return b.read(kVend, kVendRows,
                {{kVendVendor, "vendor", sb::text(true)},
                 {kVendCode, "code", sb::int32(true)},
                 {kVendId64, "id64", sb::int64(true)},
                 {kVendLabel, "label", sb::text(false)}});
}

}

#pragma GCC diagnostic pop
