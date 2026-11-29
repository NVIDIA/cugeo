// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The nanoarrow that cugeo_geometry_cudf_nanoarrow_ipc compiles reports the version
// dependencies/source-archives.lock pins for it.
//
// argv[1] is the lock. Exactly one non-comment line names nanoarrow; its
// version must equal ArrowNanoarrowVersion() and, as major * 10000 + minor *
// 100 + patch, ArrowNanoarrowVersionInt(). A lock without that line fails.
#include "vendored_nanoarrow.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
  if (argc != 2) {
    std::cerr << "usage: nanoarrow_pin_test <source-archives.lock>\n";
    return 2;
  }
  std::ifstream lock{argv[1]};
  if (!lock) {
    std::cerr << "nanoarrow_pin_test: cannot read " << argv[1] << '\n';
    return 1;
  }
  std::vector<std::string> versions;
  for (std::string line; std::getline(lock, line);) {
    std::istringstream fields{line};
    std::string name;
    std::string version;
    if (fields >> name >> version && name == "nanoarrow") versions.push_back(version);
  }
  if (versions.size() != 1) {
    std::cerr << "nanoarrow_pin_test: the lock pins nanoarrow " << versions.size()
              << " times\n";
    return 1;
  }
  int major{};
  int minor{};
  int patch{};
  char dot1{};
  char dot2{};
  std::istringstream parts{versions.front()};
  if (!(parts >> major >> dot1 >> minor >> dot2 >> patch) || dot1 != '.' || dot2 != '.' ||
      parts.peek() != std::char_traits<char>::eof()) {
    std::cerr << "nanoarrow_pin_test: lock version " << versions.front()
              << " is not <major>.<minor>.<patch>\n";
    return 1;
  }
  std::string const compiled{ArrowNanoarrowVersion()};
  if (compiled != versions.front() ||
      ArrowNanoarrowVersionInt() != major * 10000 + minor * 100 + patch) {
    std::cerr << "nanoarrow_pin_test: compiled nanoarrow " << compiled << " ("
              << ArrowNanoarrowVersionInt() << "), lock pins " << versions.front() << '\n';
    return 1;
  }
  std::cout << "nanoarrow_pin_test: ok " << compiled << '\n';
  return 0;
}
