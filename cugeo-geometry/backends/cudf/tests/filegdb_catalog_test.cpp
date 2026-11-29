// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_catalog.hpp"
#include "support/expect_status.hpp"

#include <cassert>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <set>
#include <unistd.h>

using namespace cugeo::geometry::cudf::detail;
using cugeo::geometry::cudf::test::expect_status;
namespace {
thread_local bool refuse_allocation = false;
}
[[gnu::noinline]] void* operator new(std::size_t bytes) {
  if (refuse_allocation) {
    refuse_allocation = false;
    throw std::bad_alloc{};
  }
  if (auto p = std::malloc(bytes ? bytes : 1))
    return p;
  throw std::bad_alloc{};
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }
namespace {
template <class Action> void allocation_case(Action const& action) {
  bool failed = false;
  refuse_allocation = true;
  try {
    action();
  } catch (std::bad_alloc const& error) {
    refuse_allocation = false;
    assert(allocation_failure_status(error) == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED);
    failed = true;
  }
  refuse_allocation = false;
  assert(failed);
}
void allocations(char const* directory, char const* name) {
  allocation_case([&] { filegdb::Catalog c(directory); });
  filegdb::Catalog catalog(directory);
  allocation_case([&] { catalog.bind(name); });
  std::vector<std::uint8_t> utf16(128, 0x61);
  allocation_case([&] { filegdb::decode_utf16(utf16); });
  std::string filename;
  for (auto const& t : catalog.tables()) {
    if (t.name && *t.name == name) {
      char buffer[40];
      std::snprintf(buffer, sizeof(buffer), "a%08x", t.object_id);
      filename = buffer;
    }
  }
  assert(!filename.empty());
  auto read_file = [&](char const* extension) {
    std::ifstream in(std::filesystem::path(directory) / (filename + extension), std::ios::binary);
    assert(in);
    return std::vector<std::uint8_t>{std::istreambuf_iterator<char>(in), {}};
  };
  auto table = read_file(".gdbtable"), index = read_file(".gdbtablx");
  auto h = filegdb::parse_table_header(table, table.size());
  std::uint32_t n{};
  for (unsigned i = 0; i < 4; ++i)
    n |= std::uint32_t(table.at(h.descriptor_offset + i)) << (8 * i);
  auto descriptor = std::span(table).subspan(h.descriptor_offset, n + 4);
  allocation_case([&] { filegdb::parse_schema(h, descriptor); });
  auto schema = filegdb::parse_schema(h, descriptor);
  filegdb::TableReader reader = [&](auto at, auto out) {
    std::copy_n(table.data() + at, out.size(), out.data());
  };
  allocation_case([&] { filegdb::parse_index(schema, index, reader); });
  filegdb::CatalogItem item;
  item.path = "\\a feature dataset name beyond SSO\\table";
  allocation_case([&] { item.feature_dataset(); });
}
struct DescriptorZero final {
  DescriptorZero() { ::close(STDIN_FILENO); }
  ~DescriptorZero() {
    errno = 0;
    assert(::fcntl(STDIN_FILENO, F_GETFD) == -1 && errno == EBADF);
  }
};
std::string hex(std::string const& s) {
  constexpr char digits[] = "0123456789abcdef";
  std::string out;
  for (unsigned char c : s) {
    out += digits[c >> 4];
    out += digits[c & 15];
  }
  return out.empty() ? "-" : out;
}
std::string hex(std::optional<std::string> const& s) { return s ? hex(*s) : "-"; }
auto identity(cugeo_geometry_cudf_identity id) { return std::pair{id.hi, id.lo}; }
void distinct(filegdb::Binding const& a, filegdb::Binding const& b) {
  assert(identity(a.schema_identity()) != identity(b.schema_identity()));
  assert(identity(a.row_identity()) != identity(b.row_identity()));
  assert(identity(a.cache_identity()) != identity(b.cache_identity()));
  auto zero = std::pair<std::uint64_t, std::uint64_t>{};
  if (a.schema().geometry_type() != 0 && b.schema().geometry_type() != 0)
    assert(identity(a.geometry_identity()) != identity(b.geometry_identity()));
  assert((identity(a.geometry_identity()) != zero) == (a.schema().geometry_type() != 0));
}
void print(filegdb::Binding const& b) {
  std::cout << "B " << hex(b.item().name) << ' ' << hex(b.item().feature_dataset()) << ' '
            << unsigned(b.schema().geometry_type()) << ' ' << b.schema().has_z() << ' '
            << b.schema().has_m() << '\n';
  for (auto const& f : b.schema().fields) {
    std::cout << "F " << hex(f.name) << ' ' << unsigned(f.type) << ' ' << f.nullable << '\n';
    if (f.type == filegdb::FieldType::Geometry)
      std::cout << "G " << hex(f.geometry->crs_wkt) << ' ' << f.geometry->crs_known << '\n';
  }
  for (auto const& row : b.rows())
    std::cout << "R " << row.object_id << ' ' << row.offset << ' ' << row.bytes << '\n';
}
}
int main(int argc, char** argv) {
  if (argc < 3)
    return 2;
  // A host can enter with stdin closed: the source must own and retire fd 0.
  DescriptorZero descriptor_zero;
  try {
    filegdb::Catalog catalog(argv[1]);
    for (auto const& t : catalog.tables())
      std::cout << "T " << t.object_id << ' ' << t.format << ' ' << hex(t.name) << '\n';
    for (auto const& i : catalog.items())
      std::cout << "I " << i.object_id << ' ' << hex(i.name) << ' ' << hex(i.path) << ' '
                << hex(i.type) << '\n';
    expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [&] { catalog.bind(""); });
    expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [&] { catalog.bind("missing logical layer"); });
    expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [&] { catalog.bind("display alias"); });
    auto binding = catalog.bind(argv[2]);
    auto second = catalog.bind(argv[2]);
    distinct(binding, second);
    auto detached = filegdb::Catalog(argv[1]).bind(argv[2]);
    detached.check_unchanged();
    distinct(binding, detached);
    if (argc == 4) {
      if (std::string_view(argv[3]) == "--chdir") {
        assert(::chdir("/") == 0);
        binding.check_unchanged();
      } else if (std::string_view(argv[3]) == "--directory-rename" ||
                 std::string_view(argv[3]) == "--directory-replace") {
        std::filesystem::path directory(argv[1]);
        auto old = directory;
        old += ".held-test";
        std::filesystem::rename(directory, old);
        if (std::string_view(argv[3]) == "--directory-replace")
          std::filesystem::create_directory(directory);
        expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { binding.check_unchanged(); });
        return 0;
      } else if (std::string_view(argv[3]) == "--allocations") {
        allocations(argv[1], argv[2]);
      } else {
        auto other = catalog.bind(argv[3]);
        distinct(binding, other);
      }
    }
    if (argc == 5) {
      std::filesystem::path component = std::filesystem::path(argv[1]) / argv[4];
      auto temporary = component;
      temporary += ".held-test";
      if (std::string_view(argv[3]) == "rename") {
        std::filesystem::rename(component, temporary);
      } else if (std::string_view(argv[3]) == "replace") {
        std::filesystem::copy_file(component, temporary);
        std::filesystem::rename(temporary, component);
      } else
        return 2;
      expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, [&] { binding.check_unchanged(); });
      return 0;
    }
    binding.check_unchanged();
    print(binding);
  } catch (StatusError const& e) {
    std::cout << "STATUS " << e.status() << '\n';
  }
}
