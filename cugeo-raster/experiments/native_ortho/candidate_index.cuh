// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_LOCAL_CANDIDATE_INDEX_CUH
#define CUGEO_LOCAL_CANDIDATE_INDEX_CUH

#include <stddef.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include "inverse.h"

#ifdef __CUDACC__
#define CUGEO_LOCAL_HOST_DEVICE __host__ __device__
#else
#define CUGEO_LOCAL_HOST_DEVICE
#endif

struct CandidateNode {
  double lo[2], hi[2];
  size_t end, cell;
  size_t min_cell, max_cell;
};

struct CandidateIndex {
  const CandidateNode* nodes;
  const size_t* fallback;
  size_t node_count, fallback_count;
  bool spatial = false;
  const size_t* device_fallback_count = nullptr;
};

CUGEO_LOCAL_HOST_DEVICE inline bool bounded(const cugeo_local_inverse_cell& cell) {
  if (cell.kind != CUGEO_LOCAL_CELL_FINITE) return false;
  for (int k = 0; k < 2; ++k)
    if (!(cell.world_lo[k] >= -DBL_MAX && cell.world_hi[k] <= DBL_MAX &&
          cell.world_lo[k] <= cell.world_hi[k])) return false;
  return true;
}

struct UnboundedCell {
  const cugeo_local_inverse_cell* cells;
  CUGEO_LOCAL_HOST_DEVICE bool operator()(size_t i) const {
    const auto& cell = cells[i];
    return cell.kind != CUGEO_LOCAL_CELL_EMPTY && cell.kind != CUGEO_LOCAL_CELL_HOLE &&
           !bounded(cell);
  }
};

CUGEO_LOCAL_HOST_DEVICE inline void spatial_cell_bounds(
    CandidateNode& node, const cugeo_local_inverse_cell& cell) {
  bool finite = bounded(cell);
  for (int k = 0; k < 2; ++k) {
    node.lo[k] = finite ? cell.world_lo[k] : INFINITY;
    node.hi[k] = finite ? cell.world_hi[k] : -INFINITY;
  }
}

CUGEO_LOCAL_HOST_DEVICE inline bool intersects(const CandidateNode& node, double x, double y) {
  return !(x < node.lo[0] || x > node.hi[0] || y < node.lo[1] || y > node.hi[1]);
}

struct Candidates {
  CandidateIndex index;
  size_t node = 0, fallback = 0, pending = SIZE_MAX;
  size_t lower = 0;
  bool exhausted = false;
  double x, y;

  CUGEO_LOCAL_HOST_DEVICE Candidates(CandidateIndex i, double qx, double qy) : index(i), x(qx), y(qy) {
    if (index.device_fallback_count) index.fallback_count = *index.device_fallback_count;
  }
  CUGEO_LOCAL_HOST_DEVICE size_t next() {
    if (pending == SIZE_MAX) {
      if (index.spatial && !exhausted) {
        size_t at = 0;
        while (at < index.node_count) {
          const auto& entry = index.nodes[at];
          if (entry.max_cell < lower || entry.min_cell >= pending ||
              !intersects(entry, x, y)) { at = entry.end; continue; }
          if (entry.end == at + 1) pending = entry.cell;
          ++at;
        }
        if (pending == SIZE_MAX) exhausted = true;
        else lower = pending + 1;
      } else if (!index.spatial) while (node < index.node_count) {
        const auto& entry = index.nodes[node];
        if (!intersects(entry, x, y)) { node = entry.end; continue; }
        ++node;
        if (entry.cell != SIZE_MAX) { pending = entry.cell; break; }
      }
    }
    // Both lists retain lattice order, including which shared root supplies payload.
    if (fallback < index.fallback_count && index.fallback[fallback] < pending)
      return index.fallback[fallback++];
    size_t result = pending;
    pending = SIZE_MAX;
    return result;
  }
};

CUGEO_LOCAL_HOST_DEVICE inline CandidateNode spatial_node(size_t width, size_t height,
                                                         size_t i, size_t& parent) {
  size_t x = 0, y = 0, w = width, h = height, at = 0;
  parent = SIZE_MAX;
  while (at != i) {
    bool horizontal = w >= h && w > 1;
    size_t split = (horizontal ? w : h) / 2;
    size_t left_count = horizontal ? split * h : w * split;
    size_t right = at + 2 * left_count;
    parent = at;
    if (i < right) {
      ++at;
      if (horizontal) w = split;
      else h = split;
    } else {
      at = right;
      if (horizontal) { x += split; w -= split; }
      else { y += split; h -= split; }
    }
  }
  CandidateNode node = {};
  node.end = i + 2 * w * h - 1;
  node.min_cell = y * width + x;
  node.max_cell = (y + h - 1) * width + x + w - 1;
  bool leaf = w == 1 && h == 1;
  size_t left_count = w >= h && w > 1 ? (w / 2) * h : w * (h / 2);
  node.cell = leaf ? node.min_cell : i + 2 * left_count;
  return node;
}

#undef CUGEO_LOCAL_HOST_DEVICE
#endif
