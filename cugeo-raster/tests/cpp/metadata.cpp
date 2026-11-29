// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Merge-tier C++ copied snapshots against generated GDAL 3.8.4 catalogs.
#include <cugeo/raster/dataset.hpp>
#include <cugeo/raster/jpeg2000.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>

namespace {
std::string hex(const std::string &value) {
  if (value.empty()) return "~";
  const char *digits = "0123456789abcdef";
  std::string result;
  for (char byte : value) {
    auto code = static_cast<unsigned char>(byte);
    result += digits[code >> 4];
    result += digits[code & 15];
  }
  return result;
}

void render(const cugeo::raster::metadata_catalog &catalog, std::size_t image,
            std::ostream &output) {
  output << "discovery " << catalog.discovery << '\n';
  for (std::size_t scope = 0; scope <= catalog.descriptions.size(); ++scope) {
    auto band = scope == 0 ? std::int64_t{-1} : static_cast<std::int64_t>(scope-1);
    std::vector<const cugeo::raster::metadata_domain *> domains;
    output << "scope " << image << ' ' << scope << "\nnames";
    for (const auto &domain : catalog.domains) {
      if (domain.band_index != band) continue;
      domains.push_back(&domain);
      if (domain.listed) {
        output << ' ' << (domain.name.empty() ? "-" : hex(domain.name));
      }
    }
    output << '\n';
    std::sort(domains.begin(), domains.end(), [](const auto *left, const auto *right) { return left->name < right->name; });
    for (const auto *domain : domains) {
      output << "domain " << hex(domain->name) << ' ' << domain->kind << ' ' << domain->listed << ' ' << domain->availability << '\n';
      for (const auto &item : domain->items)
        output << "item " << (item.key ? hex(*item.key) : "-") << ' ' << hex(item.value) << ' ' << hex(item.raw) << '\n';
    }
    if (scope != 0) {
      const auto emit = [&](const char *field, const cugeo::raster::metadata_text &text) {
        output << field << ' ' << text.status << ' ' << (text.value ? hex(*text.value) : "-") << '\n';
      };
      emit("description", catalog.descriptions[scope-1]);
      emit("unit", catalog.units[scope-1]);
    }
  }
}
}

int main(int argc, char **argv) {
  if (argc != 2) return 1;
  const std::filesystem::path root(argv[1]);
  std::ifstream cases(root/"catalog_cases.txt");
  std::size_t checked = 0;
  for (std::string name; std::getline(cases, name);) {
    std::vector<cugeo::raster::metadata_catalog> snapshots;
    if (name.ends_with(".tif")) {
      auto source = cugeo::raster::dataset::open((root/name).string());
      for (std::uint64_t image = 0; image < source.info().image_count; ++image)
        snapshots.push_back(source.metadata(image));
      source.close();
    } else {
      auto source = cugeo::raster::io::jpeg2000::source::open((root/name).string());
      snapshots.push_back(source.metadata());
      source.close();
    }
    std::ostringstream actual;
    for (std::size_t image = 0; image < snapshots.size(); ++image)
      render(snapshots[image], image, actual);
    std::ifstream file(root/(name+".catalog.txt"));
    std::string expected((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (expected.empty() || expected != actual.str()) {
      std::cerr << "metadata snapshot differs from GDAL: " << name << '\n';
      return 1;
    }
    ++checked;
  }
  if (checked == 0) return 1;
  std::cout << "C++ metadata snapshots passed: " << checked << " fixtures\n";
}
