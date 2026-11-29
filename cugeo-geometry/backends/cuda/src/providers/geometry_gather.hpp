// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cuda_cpp_internal.hpp"
#include "../device/geometry_gather.h"

namespace cugeo_geometry_cuda::cuda_cpp {

// Allocates one four-slot Region column with checked host capacities, with
// GeometryColumn::source_families when source_families is set (an Intersects
// evaluation's packed operand). No work is queued. The caller owns the result
// and keeps it alive through every queued use.
std::unique_ptr<Geometry> allocate_gather_regions(
    Context*, uint64_t rows, cugeo_geometry_cuda_cpp_gather_counts, cugeo_geometry_cuda_geometry_identity,
    bool source_families = false);

// Queues the shared gather fill into an allocated column. Counts, source views,
// selection maps and scratch are borrowed until the caller's checked retirement.
// Optional device totals bound the live parts/rings/vertices within the allocated
// capacities; an invariant violation sets fault and suppresses subsequent copies.
// Does not synchronize, validate public descriptors or replace operation stats.
void fill_gather_regions(Context*, Geometry&, cugeo_geometry_cuda_cpp_gather_selection,
    const cugeo_geometry_cuda_cpp_gather_counts*, void* scratch, uint64_t scratch_bytes,
    const cugeo_geometry_cuda_cpp_gather_counts* device_totals, uint32_t* fault, cugeo_geometry_cuda_stats*, uint8_t null_family = 3);

// Copies rows in selection order into the region layout, retaining duplicates,
// NULL, typed EMPTY, family, dimensions and members; a row of a Point-layout view
// (point set) becomes its Point's region row, a NULL one of the family a decode
// of the output's rows gives a NULL row (CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT). views[0..source_count) is borrowed
// host storage of checked layouts; its device spans and in.rows[0..in.count) and optional
// in.source_of[0..in.count) are immutable, same-context, ready on c->stream and
// borrowed through return. source_count is nonzero; a nonempty selection with
// omitted source_of requires one source. Empty selections may omit both spans.
// Every source index must be in range, including NULL-row sentinels;
// the device checks row/source indices and reports the earliest invalid position
// as CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. The caller checks spans, scan capacity and in.identity,
// supplies a saturating in.count * maximum source-parts bound, serializes c,
// makes c current, checks kernel readiness, initializes optional stats and opens
// AllocationPlan. A null stats output omits residency samples. Only
// in's rows/source_of/count/identity are read. Assurance/SRID and producer
// ordering belong to the caller;
// this helper requires no VALID source and establishes no validity evidence.
// Returns completed owned storage after checked stream retirement; no input is
// retained. Checked sizing/allocation/device failures throw Failure or bad_alloc.
std::unique_ptr<Geometry> gather_regions(
    Context* c, const cugeo_geometry_cuda_cpp_gather_source* views, uint32_t source_count,
    const cugeo_geometry_cuda_cuda_geometry_gather_desc& in, uint64_t parts_bound, cugeo_geometry_cuda_stats* stats);

// WKB gather, serializing selected decoded sources when mixed with WKB.
// Sources and selection remain immutable
// through return. Caller holds c's serialization/Scope and context lifetime;
// this owner validates selection, identity/assurance and producer ordering,
// copies complete rows and sparse facts, and validates the completed output.
// A null stats output omits residency samples.
// The public gather and private_wkb::Geometry::gather envelopes own the
// descriptor header, extension, reserved-word and flag checks and run them
// before any owner, retain or allocation; this owner does not repeat them.
std::unique_ptr<Geometry> gather_wkb(Context* c,const Geometry* const* sources,uint32_t source_count,
    const cugeo_geometry_cuda_cuda_geometry_gather_desc& selection,cugeo_geometry_cuda_stats* stats);

}  // namespace cugeo_geometry_cuda::cuda_cpp
