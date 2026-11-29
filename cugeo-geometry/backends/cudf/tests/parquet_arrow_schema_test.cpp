// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// arrow_schema_declaration against pyarrow's verdict on ARROW:schema pairs.
//
// tests/fixtures/arrow_schema_pairs/generate.py writes pairs.inc: value pairs
// that differ in one type parameter, nullability, name, child, dictionary
// encoding or metadata entry, or only in bytes pyarrow does not compare, each
// with pyarrow's verdict; `geo` pairs with GeoParquet 1.1's dataset rule;
// `pandas` pairs with the dataset rule that a RangeIndex's bounds are per file;
// and values that do not decode. Two values have equal declarations
// exactly when the verdict is equal, and a refused value raises
// CUGEO_GEOMETRY_CUDF_IO_ERROR, or CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE for a field type newer than the
// decoded Arrow format. Host-only: no device work.
#include "parquet_source_internal.hpp"
#include "api_boundary.hpp"

#include "fixtures/arrow_schema_pairs/pairs.inc"

#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

namespace {

namespace internal = cugeo::geometry::cudf::detail::parquet_source_internal;

int failures{};

void expect(bool condition, std::string const& message)
{
  if (condition) return;
  std::cerr << "parquet_arrow_schema_test: " << message << '\n';
  ++failures;
}

std::optional<std::string> declaration(std::string_view value, std::string const& what)
{
  try {
    return internal::arrow_schema_declaration(value);
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    expect(false, what + ": status " + std::to_string(error.status()) + ": " + error.what());
  }
  return std::nullopt;
}

template <class Pairs>
void check_pairs(Pairs const& pairs, std::string const& group)
{
  for (auto const& pair : pairs) {
    std::string const name = group + " " + pair.name;
    auto const left = declaration(pair.left, name + " left");
    auto const right = declaration(pair.right, name + " right");
    if (!left || !right) continue;
    expect(*left == *declaration(pair.left, name + " left again"),
           name + ": one value has one declaration");
    expect((*left == *right) == pair.equal,
           name + ": declarations " + (*left == *right ? "equal" : "differ") +
               ", expected " + (pair.equal ? "equal" : "different"));
  }
}

void check_invalid()
{
  for (auto const& value : arrow_schema_pairs::kInvalid) {
    std::string const name = std::string{"invalid "} + value.name;
    auto const wanted = value.unsupported ? CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE : CUGEO_GEOMETRY_CUDF_IO_ERROR;
    try {
      internal::arrow_schema_declaration(value.value);
      expect(false, name + ": decoded");
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      expect(error.status() == wanted, name + ": status " +
                                           std::to_string(error.status()) +
                                           ", expected " + std::to_string(wanted) +
                                           ": " + error.what());
    }
  }
}

}

int main()
{
  check_pairs(arrow_schema_pairs::kPairs, "pair");
  check_pairs(arrow_schema_pairs::kGeoPairs, "geo pair");
  check_pairs(arrow_schema_pairs::kPandasPairs, "pandas pair");
  check_invalid();
  if (failures != 0) return 1;
  std::cout << "parquet_arrow_schema_test: ok\n";
  return 0;
}
