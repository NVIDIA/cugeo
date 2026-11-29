// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the reference's polygonization and area building over MakeValid's
// edges, one round at a time: the directed edges of a round linked at every
// node (each incoming edge to the next outgoing one
// counterclockwise, then within each maximal ring to the next outgoing one
// of that ring clockwise; region_union_rings.cu shares this), the pairs
// whose two directions share a maximal ring (dangles
// and cut edges, which the polygonization deletes), and the area build: each
// hole (a counterclockwise minimal ring) in the smallest shell containing it
// (region_union_holes.cu), a face's parent the larger face
// one of whose holes is that face's shell, the faces with an
// even number of ancestors kept, and the edges between a kept face and any
// other face or none removed (parents_kernel states why the reference's order among
// equal envelopes decides neither).
// Does not own: the edges (make_valid_edges.cu), the rounds' sequence and
// the area they leave (make_valid.cu).
#include "make_valid_internal.cuh"

namespace cugeo_geometry_cuda::make_valid::detail {
namespace {

namespace rud = cugeo_geometry_cuda::region_union::detail;
using segments::thread_count;
using segments::thread_index;

struct LeastPosition {
    const uint64_t* min_label;
    __device__ bool operator()(uint64_t p) const { return min_label[p] == p; }
};

struct OutEnd {
    __device__ bool operator()(const End& e) const { return e.in == 0; }
};

__global__ void star_at_kernel(const End* star, uint64_t count, uint64_t* star_at) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) star_at[star[i].edge] = i;
}

__global__ void bridges_kernel(const uint64_t* max_label, uint64_t pairs, uint8_t* bridge) {
    for (uint64_t i = thread_index(); i < pairs; i += thread_count())
        bridge[i] = max_label[2 * i] == max_label[2 * i + 1];
}

struct HoleRing {
    const Ring* rings;
    bool hole;
    __device__ bool operator()(uint64_t r) const { return (rings[r].hole != 0) == hole; }
};

__device__ uint64_t ring_at(const RoundRings& round, uint64_t p) {
    return round.ring_of_label[round.min_label[p]];
}

// The face of position p: its ring when a shell, else the shell its ring
// (a hole) is placed in, or kNone64.
__device__ uint64_t face_of(const RoundRings& round, const uint64_t* key, uint64_t p) {
    const uint64_t r = ring_at(round, p);
    if (!round.rings[r].hole) return r;
    const uint64_t shell = key[r] >> 2;
    return shell == r ? kNone64 : shell;
}

__global__ void ring_sizes_kernel(RoundRings round, uint64_t* sizes, uint64_t* sym_low,
                                  uint64_t* sym_high) {
    for (uint64_t p = thread_index(); p < round.count; p += thread_count()) {
        const uint64_t r = ring_at(round, p);
        atomicAdd(reinterpret_cast<unsigned long long*>(sizes + r), 1ull);
        if (!round.rings[r].hole) continue;
        const uint64_t q = ring_at(round, p ^ 1);
        atomicMin(reinterpret_cast<unsigned long long*>(sym_low + r),
                  static_cast<unsigned long long>(q));
        atomicMax(reinterpret_cast<unsigned long long*>(sym_high + r),
                  static_cast<unsigned long long>(q));
    }
}

// A shell that is a placed hole reversed (the same edges)
// has the hole's shell as its parent.
// The reference's order among shells decides no hole's shell: the round's rings bound
// the faces of a planar arrangement, so the shells that contain a hole are
// nested, and a shell nested in another lies in a hole of the outer face
// whose envelope is strictly inside the outer shell's (a hole with the outer
// shell's envelope reaches its four sides, so touches the shell at two or
// more points, which would split the face). So no two candidate shells share
// an envelope. The reference sorts faces by decreasing floating-point envelope area so
// that a parent precedes its child; where the two areas round equal, the
// parent is still assigned, as the nesting requires.
__global__ void parents_kernel(RoundRings round, const uint64_t* key, const uint64_t* holes,
                               uint64_t hole_count, const uint64_t* sizes,
                               const uint64_t* sym_low, const uint64_t* sym_high,
                               uint64_t* parent) {
    for (uint64_t i = thread_index(); i < hole_count; i += thread_count()) {
        const uint64_t h = holes[i];
        const uint64_t shell = key[h] >> 2;
        if (shell == h) continue;
        const uint64_t j = sym_low[h];
        if (j != sym_high[h] || round.rings[j].hole || sizes[j] != sizes[h]) continue;
        parent[j] = shell;
    }
}

__global__ void keep_kernel(RoundRings round, const uint64_t* shells, uint64_t shell_count,
                            const uint64_t* parent, uint8_t* kept, uint8_t* faces) {
    for (uint64_t i = thread_index(); i < shell_count; i += thread_count()) {
        const uint64_t s = shells[i];
        uint64_t ancestors = 0;
        for (uint64_t f = parent[s]; f != kNone64 && ancestors <= round.ring_count; f = parent[f])
            ++ancestors;
        kept[s] = ancestors % 2 == 0;
        faces[round.rings[s].row] = 1;
    }
}

__global__ void remove_kernel(RoundRings round, const uint64_t* key, const uint8_t* kept,
                              uint32_t round_number, uint32_t* removed) {
    for (uint64_t i = thread_index(); 2 * i < round.count; i += thread_count()) {
        const uint64_t a = face_of(round, key, 2 * i), b = face_of(round, key, 2 * i + 1);
        const bool in_a = a != kNone64 && kept[a], in_b = b != kNone64 && kept[b];
        if (in_a != in_b) removed[round.edges[2 * i] >> 1] = round_number;
    }
}

}  // namespace

int link_rings(const Edges& edges, const uint64_t* positions, uint64_t count, const int8_t* forward,
               Failures failure, Scope& keep, RoundRings& out, Workspace& ws, End** star) {
    out = {};
    out.count = count;
    out.edges = positions;
    if (!count) return 0;
    const auto stream = ws.stream;
    const Lines& runs = edges.directed;
    const uint64_t end_count = 2 * count;
    Scope scope(ws);
    auto* ends = scope.get<End>(end_count);
    auto* next_max = scope.get<uint64_t>(count);
    auto* next_min = scope.get<uint64_t>(count);
    out.max_label = keep.get<uint64_t>(count);
    out.min_label = keep.get<uint64_t>(count);
    const auto bytes = count * sizeof(uint64_t);
    if (int s = rud::write_ends(runs, positions, count, forward, ends, stream, &ws.launches))
        return s;
    if (int s = rud::sort_ends(ends, end_count, ws)) return s;
    if (int s = int(cudaMemsetAsync(next_max, 0xff, bytes, stream))) return s;
    if (int s = rud::link_maximal(ends, end_count, next_max, failure, stream, &ws.launches))
        return s;
    if (int s = rud::cycle_labels(next_max, count, out.max_label, ws)) return s;
    if (int s = int(cudaMemsetAsync(next_min, 0xff, bytes, stream))) return s;
    if (int s = rud::link_minimal(ends, end_count, out.max_label, next_min, failure, stream,
                                  &ws.launches))
        return s;
    if (int s = rud::cycle_labels(next_min, count, out.min_label, ws)) return s;
    if (star) {
        *star = keep.get<End>(count);
        auto* selected = scope.get<uint64_t>(1);
        if (int s = segments::select_if(ends, end_count, OutEnd{}, *star, selected, ws)) return s;
    }
    auto* leaders = scope.get<uint64_t>(count);
    {
        auto* selected = scope.get<uint64_t>(1);
        if (int s = segments::select_indices(count, LeastPosition{out.min_label}, leaders,
                                             selected, ws, out.ring_count))
            return s;
    }
    const uint64_t rings = out.ring_count;
    auto* edge_offset = scope.get<uint64_t>(count);
    auto* ring_offsets = keep.get<uint64_t>(rings + 1);
    auto* chunked = scope.get<uint8_t>(rings);
    auto* chunk_total = scope.get<uint64_t>(1);
    out.ring_of_label = keep.get<uint64_t>(count);
    if (int s = int(cudaMemsetAsync(chunk_total, 0, sizeof(uint64_t), stream))) return s;
    if (int s = rud::walk_rings(runs, positions, leaders, rings, next_min, out.min_label,
                                edge_offset, ring_offsets, chunked, chunk_total,
                                out.ring_of_label, count, failure, stream, &ws.launches))
        return s;
    if (int s = exclusive_sum(ring_offsets, rings + 1, ws, out.ring_points)) return s;
    uint64_t chunks = 0;
    ws.download(&chunks, chunk_total, sizeof(chunks));
    out.points = keep.get<Point>(out.ring_points);
    out.rings = keep.get<Ring>(rings);
    if (int s = rud::write_ring_points(runs, positions, count, forward, out.min_label,
                                       out.ring_of_label, leaders, false, ring_offsets,
                                       edge_offset, out.points, ws))
        return s;
    return rud::classify_rings(runs, positions, leaders, rings, out.max_label, ring_offsets,
                               out.points, chunked, chunks, out.rings, failure, ws);
}

int star_positions(const End* star, uint64_t count, uint64_t* star_at, cudaStream_t stream,
                   uint64_t* launches) {
    if (!count) return 0;
    star_at_kernel<<<grid(count), kThreads, 0, stream>>>(star, count, star_at);
    ++*launches;
    return int(cudaGetLastError());
}

int mark_bridges(const RoundRings& round, uint8_t* bridge, cudaStream_t stream,
                 uint64_t* launches) {
    const uint64_t pairs = round.count / 2;
    if (!pairs) return 0;
    bridges_kernel<<<grid(pairs), kThreads, 0, stream>>>(round.max_label, pairs, bridge);
    ++*launches;
    return int(cudaGetLastError());
}

int build_area(const Edges& edges, const RoundRings& round, uint32_t round_number,
               uint64_t subjects, uint64_t chunk_pairs, uint32_t* removed, uint8_t* faces,
               Workspace& ws) {
    (void)edges;
    const uint64_t rings = round.ring_count;
    if (!rings) return 0;
    const auto stream = ws.stream;
    Scope scope(ws);
    auto* shells = scope.get<uint64_t>(rings);
    auto* holes = scope.get<uint64_t>(rings);
    auto* shell_word = scope.get<uint64_t>(1);
    auto* hole_word = scope.get<uint64_t>(1);
    uint64_t shell_count = 0, hole_count = 0;
    if (int s = segments::select_indices(rings, HoleRing{round.rings, false}, shells, shell_word,
                                         ws, shell_count))
        return s;
    if (int s = segments::select_indices(rings, HoleRing{round.rings, true}, holes, hole_word, ws,
                                         hole_count))
        return s;
    auto* key = scope.get<uint64_t>(rings);
    auto* row_shells = scope.get<uint64_t>(subjects + 1);
    // Unplaced holes are no failure here: they bound no face.
    auto* ignored_word = scope.get<uint64_t>(1);
    auto* ignored_status = scope.get<uint32_t>(subjects);
    const Failures ignored{ignored_word, ignored_status, 1};
    if (int s = rud::row_shell_offsets(round.rings, shells, shell_word, subjects, row_shells,
                                       stream, &ws.launches))
        return s;
    if (hole_count &&
        (cudaMemsetAsync(ignored_word, 0xff, sizeof(uint64_t), stream) != cudaSuccess ||
         cudaMemsetAsync(ignored_status, 0xff, subjects * sizeof(uint32_t), stream) != cudaSuccess))
        return int(cudaGetLastError());
    if (int s = rud::place_free_holes(round.rings, round.points, round.ring_points, shells,
                                      shell_count, row_shells, subjects, holes, hole_count,
                                      chunk_pairs, rud::kOwnHoleKey, key, ignored, ws))
        return s;
    auto* sizes = scope.get<uint64_t>(rings);
    auto* sym_low = scope.get<uint64_t>(rings);
    auto* sym_high = scope.get<uint64_t>(rings);
    auto* parent = scope.get<uint64_t>(rings);
    auto* kept = scope.get<uint8_t>(rings);
    const auto ring_bytes = rings * sizeof(uint64_t);
    if (cudaMemsetAsync(sizes, 0, ring_bytes, stream) != cudaSuccess ||
        cudaMemsetAsync(sym_low, 0xff, ring_bytes, stream) != cudaSuccess ||
        cudaMemsetAsync(sym_high, 0, ring_bytes, stream) != cudaSuccess ||
        cudaMemsetAsync(parent, 0xff, ring_bytes, stream) != cudaSuccess ||
        cudaMemsetAsync(kept, 0, rings, stream) != cudaSuccess)
        return int(cudaGetLastError());
    ring_sizes_kernel<<<grid(round.count), kThreads, 0, stream>>>(round, sizes, sym_low, sym_high);
    ++ws.launches;
    if (hole_count) {
        parents_kernel<<<grid(hole_count), kThreads, 0, stream>>>(
            round, key, holes, hole_count, sizes, sym_low, sym_high, parent);
        ++ws.launches;
    }
    if (shell_count) {
        keep_kernel<<<grid(shell_count), kThreads, 0, stream>>>(round, shells, shell_count, parent,
                                                                kept, faces);
        ++ws.launches;
    }
    remove_kernel<<<grid(round.count / 2), kThreads, 0, stream>>>(round, key, kept, round_number,
                                                                  removed);
    ++ws.launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::make_valid::detail
