// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand CPU traversal controls; CUDA construction/reduction requires GPU controls.
#include "candidate_index.cuh"
#include "inverse.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition) {
  if (!condition) throw std::runtime_error("spatial hierarchy control failed");
}

std::vector<CandidateNode> build(size_t width, size_t height,
                                const std::vector<cugeo_local_inverse_cell>& cells) {
  size_t count = cells.size();
  std::vector<CandidateNode> nodes(2 * count - 1);
  std::vector<unsigned> seen(count, 0);
  for (size_t i = 0; i < nodes.size(); ++i) {
    size_t parent;
    auto node = spatial_node(width, height, i, parent);
    require(node.end > i && node.end <= nodes.size());
    require(i == 0 ? parent == SIZE_MAX : parent < i);
    if (node.end == i + 1) {
      require(node.cell < count);
      ++seen[node.cell];
      spatial_cell_bounds(node, cells[node.cell]);
    } else require(node.cell > i + 1 && node.cell < node.end);
    nodes[i] = node;
  }
  for (auto value : seen) require(value == 1);
  // Host reduction provides bounds independently of the device arrival protocol.
  for (size_t i = nodes.size(); i-- > 0;) {
    auto& node = nodes[i];
    if (node.end == i + 1) continue;
    for (int k = 0; k < 2; ++k) {
      node.lo[k] = std::min(nodes[i + 1].lo[k], nodes[node.cell].lo[k]);
      node.hi[k] = std::max(nodes[i + 1].hi[k], nodes[node.cell].hi[k]);
    }
  }
  return nodes;
}

std::vector<size_t> fallback_ids(const std::vector<cugeo_local_inverse_cell>& cells) {
  std::vector<size_t> fallback;
  for (size_t i = 0; i < cells.size(); ++i)
    if (UnboundedCell{cells.data()}(i)) fallback.push_back(i);
  return fallback;
}

void check(size_t width, size_t height, bool mixed) {
  size_t count = width * height;
  std::vector<cugeo_local_inverse_cell> cells(count);
  for (size_t i = 0; i < count; ++i) {
    auto& cell = cells[i];
    cell.kind = mixed ? uint32_t(i % 4) : uint32_t(CUGEO_LOCAL_CELL_FINITE);
    for (int k = 0; k < 2; ++k) {
      cell.world_lo[k] = double((i * (k + 3)) % 13) / 2;
      cell.world_hi[k] = cell.world_lo[k] + double(i % 3) / 2;
      if (cell.kind == CUGEO_LOCAL_CELL_UNRESOLVED) {
        cell.world_lo[k] = -INFINITY;
        cell.world_hi[k] = INFINITY;
      }
    }
  }
  auto nodes = build(width, height, cells);
  auto fallback = fallback_ids(cells);
  for (int x = -1; x <= 15; ++x) for (int y = -1; y <= 15; ++y) {
    std::vector<size_t> expected, actual;
    for (size_t i = 0; i < count; ++i) {
      const auto& c = cells[i];
      if (c.kind == CUGEO_LOCAL_CELL_EMPTY || c.kind == CUGEO_LOCAL_CELL_HOLE) continue;
      if (x / 2.0 >= c.world_lo[0] && x / 2.0 <= c.world_hi[0] &&
          y / 2.0 >= c.world_lo[1] && y / 2.0 <= c.world_hi[1]) expected.push_back(i);
    }
    Candidates candidates({nodes.data(), fallback.data(), nodes.size(), fallback.size(), true},
                          x / 2.0, y / 2.0);
    for (size_t i = candidates.next(); i != SIZE_MAX; i = candidates.next()) {
      require(actual.size() < count);
      actual.push_back(i);
    }
    require(actual == expected);
  }
}

void check_unbounded(size_t width, size_t height, unsigned pattern) {
  std::vector<cugeo_local_inverse_cell> cells(width * height);
  double lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY};
  for (size_t y = 0; y < height; ++y) for (size_t x = 0; x < width; ++x) {
    auto& cell = cells[y * width + x];
    bool unresolved = pattern == 0 ? y == 0 : pattern == 1 ? y == height - 1 :
        pattern == 2 ? x == width - 1 : pattern == 3 ? (x + y) % 7 == 0 : true;
    cell.kind = unresolved ? CUGEO_LOCAL_CELL_UNRESOLVED : CUGEO_LOCAL_CELL_FINITE;
    cell.world_lo[0] = unresolved ? -INFINITY : double(x);
    cell.world_hi[0] = unresolved ? INFINITY : double(x + 1);
    cell.world_lo[1] = unresolved ? -INFINITY : double(y);
    cell.world_hi[1] = unresolved ? INFINITY : double(y + 1);
    if (!unresolved) for (int k = 0; k < 2; ++k) {
      lo[k] = std::min(lo[k], cell.world_lo[k]);
      hi[k] = std::max(hi[k], cell.world_hi[k]);
    }
  }
  auto nodes = build(width, height, cells);
  auto fallback = fallback_ids(cells);
  // WARP.md: unbounded cells cannot enlarge the spatial search domain.
  for (int k = 0; k < 2; ++k) {
    require(nodes[0].lo[k] == lo[k]);
    require(nodes[0].hi[k] == hi[k]);
  }
  for (auto query : {std::pair<double, double>{width * 0.37 + 0.5, height * 0.41 + 0.5},
                     {-1, -1}, {double(width), double(height)}, {0, 0}}) {
    std::vector<size_t> expected, actual;
    for (size_t i = 0; i < cells.size(); ++i) {
      const auto& cell = cells[i];
      if (cell.kind == CUGEO_LOCAL_CELL_UNRESOLVED ||
          (query.first >= cell.world_lo[0] && query.first <= cell.world_hi[0] &&
           query.second >= cell.world_lo[1] && query.second <= cell.world_hi[1]))
        expected.push_back(i);
    }
    size_t selected = fallback.size();
    Candidates candidates({nodes.data(), fallback.data(), nodes.size(), 0, true, &selected},
                          query.first, query.second);
    for (size_t i = candidates.next(); i != SIZE_MAX; i = candidates.next()) {
      require(actual.size() < cells.size());
      actual.push_back(i);
    }
    require(actual == expected);
  }
}
}

int main() {
  size_t checks = 0;
  for (size_t width = 1; width <= 17; ++width) {
    for (size_t height = 1; height <= 17; ++height) {
      for (bool mixed : {false, true}) { check(width, height, mixed); ++checks; }
    }
  }
  for (auto shape : {std::pair<size_t, size_t>{1, 256}, {256, 1}, {19, 29}}) {
    for (bool mixed : {false, true}) { check(shape.first, shape.second, mixed); ++checks; }
  }
  for (auto shape : {std::pair<size_t, size_t>{256, 256}, {1024, 1024}, {137, 83}})
    for (unsigned pattern = 0; pattern < 5; ++pattern) {
      check_unbounded(shape.first, shape.second, pattern);
      ++checks;
    }
  std::cout << checks << " CPU hierarchy controls passed (no CUDA execution)\n";
}
