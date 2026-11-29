// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_cursor.cuh"
#include "../device/segments/primitives.cuh"
#include "cugeo/geometry/cuda/api.h"

namespace cugeo_geometry_cuda::filegdb {
namespace {
constexpr uint64_t absent = UINT64_MAX;

__device__ RowStatus shape(uint32_t type, Source& s) {
    const uint32_t base = type & 255u;
    s.dimension = ((type >> 31) & 1u) | ((type >> 29) & 2u);
    if (type & 0x20000000u) return RowStatus::unsupported_type;
    if (type & 0x1fffff00u) return RowStatus::unsupported_encoding;
    switch (base) {
    case 0: s.family = 0; break;
    case 11: s.dimension |= 3; s.family = 1; break;
    case 9: s.dimension |= 1; s.family = 1; break;
    case 21: s.dimension |= 2; s.family = 1; break;
    case 1: case 52: s.family = 1; break;
    case 18: s.dimension |= 3; s.family = 4; break;
    case 20: s.dimension |= 1; s.family = 4; break;
    case 28: s.dimension |= 2; s.family = 4; break;
    case 8: s.family = 4; break;
    case 13: s.dimension |= 3; s.family = 2; break;
    case 10: s.dimension |= 1; s.family = 2; break;
    case 23: s.dimension |= 2; s.family = 2; break;
    case 3: case 50: s.family = 2; break;
    case 15: s.dimension |= 3; s.family = 3; break;
    case 19: s.dimension |= 1; s.family = 3; break;
    case 25: s.dimension |= 2; s.family = 3; break;
    case 5: case 51: s.family = 3; break;
    case 31: case 32: case 53: case 54:
        return RowStatus::unsupported_type;
    default: return RowStatus::type;
    }
    return RowStatus::ok;
}

__device__ RowStatus inspect(const Column& c, uint64_t row, Source& s) {
    const auto span = c.spans[row];
    s = {}; s.z = s.m = absent; s.family = c.family; s.state = CUGEO_GEOMETRY_CUDA_NULL;
    if (span.reserved || span.present > 1 || span.offset > c.bytes || span.bytes > c.bytes - span.offset)
        return RowStatus::bounds;
    if (!span.present) return RowStatus::ok;
    Cursor in{c.data, span.offset, span.offset + span.bytes};
    const auto type = uint32_t(in.integer(32));
    if (!in.good()) return in.status;
    const auto code = shape(type, s);
    if (code != RowStatus::ok) return code;
    if (!s.family) {
        s.family = c.family; s.dimension = 0;
        return in.pos == in.end ? RowStatus::ok : RowStatus::trailing;
    }
    if (s.family != c.family && !(s.family == 2 && c.family == 5) && !(s.family == 3 && c.family == 6)) return RowStatus::type;
    s.family = c.family;
    if (s.dimension & ~c.axes) return RowStatus::axes;
    for (unsigned axis = 0; axis < 4; ++axis) {
        if (axis >= 2 && !(s.dimension & (1u << (axis - 2)))) continue;
        if (!isfinite(c.origin[axis]) || !isfinite(c.scale[axis]) || c.scale[axis] <= 0)
            return RowStatus::axes;
    }
    s.state = CUGEO_GEOMETRY_CUDA_EMPTY;
    if (s.family == 1) {
        s.xy = in.pos;
        const uint64_t x = in.integer(64), y = in.integer(64);
        if ((x == 0) != (y == 0)) return in.good() ? RowStatus::point_empty : in.status;
        s.points = s.parts = s.rings = x && y ? 1 : 0;
        if (s.dimension & 1) { s.z = in.pos; in.integer(64); }
        if (s.dimension & 2) { s.m = in.pos; in.integer(64); }
        if (s.points && (!isfinite(point_ordinate(x, c, 0)) || !isfinite(point_ordinate(y, c, 1))))
            return RowStatus::nonfinite;
    } else {
        s.points = in.integer(32);
        const bool polygon = s.family == 3 || s.family == 6;
        const bool line = polygon || s.family == 2 || s.family == 5;
        s.parts = s.rings = line ? 0 : s.points;
        if (s.points) {
            if (line) {
                s.parts = in.integer(32);
                if (in.good() && (!s.parts || s.parts - 1 > in.end - in.pos)) return RowStatus::counts;
                if (!polygon && s.parts > 1) s.family = 5;
            }
            for (unsigned k = 0; k < 4; ++k) in.integer(64);
            if (line) {
                s.lengths = in.pos;
                uint64_t used = 0;
                for (uint64_t part = 0; part < s.parts && in.good(); ++part) {
                    const uint64_t length = part + 1 == s.parts ? s.points - used : in.integer(32);
                    if (!in.good()) break;
                    if (length > s.points - used) return RowStatus::counts;
                    if (length == 1 || (polygon && length < 4)) return RowStatus::cardinality;
                    used += length; s.rings += length != 0;
                }
            }
            s.xy = in.pos;
            int64_t x = 0, y = 0;
            for (uint64_t v = 0; v < s.points && in.good(); ++v) {
                x = in.delta(x); y = in.delta(y);
                if (in.good() && (!isfinite(ordinate(x, c, 0)) || !isfinite(ordinate(y, c, 1))))
                    in.status = RowStatus::nonfinite;
            }
            if (polygon && in.good()) {
                Cursor lengths{c.data, s.lengths, in.end}, points{c.data, s.xy, in.end};
                uint64_t used = 0; int64_t rx = 0, ry = 0;
                for (uint64_t part = 0; part < s.parts; ++part) {
                    const uint64_t n = part + 1 == s.parts ? s.points - used : lengths.integer(32);
                    double first_x = 0, first_y = 0, last_x = 0, last_y = 0;
                    for (uint64_t v = 0; v < n; ++v) {
                        rx = points.delta(rx); ry = points.delta(ry);
                        last_x = ordinate(rx, c, 0); last_y = ordinate(ry, c, 1);
                        if (!v) { first_x = last_x; first_y = last_y; }
                    }
                    if (n && (first_x != last_x || first_y != last_y)) return RowStatus::closure;
                    used += n;
                }
            }
            if (s.dimension & 1) {
                s.z = in.pos; int64_t value = 0;
                for (uint64_t v = 0; v < s.points && in.good(); ++v) value = in.delta(value);
            }
            if (s.dimension & 2) {
                if (in.good() && s.points > 1 && in.end - in.pos == 1 && in.data[in.pos] == 0x42) {
                    ++in.pos; s.dimension &= ~2u;
                } else {
                    s.m = in.pos; int64_t value = 0;
                    for (uint64_t v = 0; v < s.points && in.good(); ++v) value = in.delta(value);
                }
            }
        }
    }
    if (!in.good()) return in.status;
    if (in.pos != in.end) return RowStatus::trailing;
    if (s.points) s.state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    return RowStatus::ok;
}

__global__ void scan_kernel(Column c, Counts* counts, Source* sources, RowStatus* statuses) {
    for (uint64_t row = segments::thread_index(); row <= c.rows; row += segments::thread_count()) {
        counts[row] = {};
        if (row == c.rows) continue;
        Source s{};
        const auto status = inspect(c, row, s);
        statuses[row] = status;
        sources[row] = s;
        if (status == RowStatus::ok) counts[row] = {s.parts, s.rings, s.points, 0};
    }
}

__global__ void emit_kernel(Column c, const Counts* counts, const Source* sources,
                            const RowStatus* statuses, Output out) {
    for (uint64_t row = segments::thread_index(); row <= c.rows; row += segments::thread_count()) {
        const Counts base = counts[row];
        out.row_parts[row] = base.parts;
        if (row == c.rows) {
            out.part_rings[base.parts] = base.rings;
            out.ring_coordinates[base.rings] = base.vertices;
            continue;
        }
        const Source s = sources[row];
        if (statuses[row] != RowStatus::ok) {
            out.states[row] = CUGEO_GEOMETRY_CUDA_NULL; out.dimensions[row] = 0; out.families[row] = uint8_t(c.family);
            continue;
        }
        out.states[row] = uint8_t(s.state); out.dimensions[row] = uint8_t(s.dimension);
        out.families[row] = uint8_t(s.family);
        if (!s.points) continue;
        const auto span = c.spans[row];
        const auto end = span.offset + span.bytes;
        Cursor xy{c.data, s.xy, end};
        int64_t x = 0, y = 0;
        for (uint64_t v = 0; v < s.points; ++v) {
            double* p = out.coordinates + 4 * (base.vertices + v);
            if (s.family == 1) {
                p[0] = point_ordinate(xy.integer(64), c, 0);
                p[1] = point_ordinate(xy.integer(64), c, 1);
            } else {
                x = xy.delta(x); y = xy.delta(y);
                p[0] = ordinate(x, c, 0); p[1] = ordinate(y, c, 1);
            }
            p[2] = p[3] = 0;
            if (s.family == 1 || s.family == 4) {
                out.part_rings[base.parts + v] = base.rings + v;
                out.ring_coordinates[base.rings + v] = base.vertices + v;
            }
        }
        if (s.family == 2 || s.family == 5 || s.family == 3 || s.family == 6) {
            Cursor lengths{c.data, s.lengths, end};
            uint64_t used = 0, rings = 0;
            for (uint64_t part = 0; part < s.parts; ++part) {
                const uint64_t length = part + 1 == s.parts ? s.points - used : lengths.integer(32);
                out.part_rings[base.parts + part] = base.rings + rings;
                if (length) out.ring_coordinates[base.rings + rings++] = base.vertices + used;
                used += length;
            }
        }
        for (unsigned axis = 2; axis < 4; ++axis) {
            const auto offset = axis == 2 ? s.z : s.m;
            if (offset == absent) continue;
            Cursor in{c.data, offset, end}; int64_t value = 0;
            for (uint64_t v = 0; v < s.points; ++v) {
                double coordinate;
                if (s.family == 1) coordinate = point_ordinate(in.integer(64), c, axis);
                else { value = in.delta(value); coordinate = ordinate(value, c, axis); }
                out.coordinates[4 * (base.vertices + v) + axis] = coordinate;
            }
        }
    }
}

struct Sum {
    __host__ __device__ Counts operator()(const Counts& a, const Counts& b) const {
        const Counts result{a.parts + b.parts, a.rings + b.rings, a.vertices + b.vertices,
                            a.overflow | b.overflow};
        return {result.parts, result.rings, result.vertices,
                result.overflow | uint64_t(result.parts < a.parts || result.rings < a.rings ||
                                           result.vertices < a.vertices)};
    }
};
}
int scan_rows(const Column& c, Counts* counts, Source* sources, RowStatus* status, void* stream) {
    if (c.rows >= scan_count_limit || c.axes > 3 || (c.family != 1 && c.family != 2 && c.family != 3 && c.family != 4 && c.family != 5 && c.family != 6))
        return cudaErrorInvalidValue;
    scan_kernel<<<segments::grid(c.rows + 1), segments::kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        c, counts, sources, status);
    return cudaGetLastError();
}
int scan_scratch(uint64_t count, uint64_t* bytes, void* stream) {
    if (!bytes || !count || count > scan_count_limit) return cudaErrorInvalidValue;
    size_t size = 0;
    const auto status = cub::DeviceScan::ExclusiveScan(nullptr, size, static_cast<Counts*>(nullptr),
        static_cast<Counts*>(nullptr), Sum{}, Counts{}, int64_t(count), static_cast<cudaStream_t>(stream));
    *bytes = size;
    return status;
}
int exclusive_scan(Counts* counts, uint64_t count, void* scratch, uint64_t bytes, void* stream) {
    if (!count || count > scan_count_limit || !scratch) return cudaErrorInvalidValue;
    size_t size = bytes;
    return cub::DeviceScan::ExclusiveScan(scratch, size, counts, counts, Sum{}, Counts{}, int64_t(count),
                                           static_cast<cudaStream_t>(stream));
}
int emit(const Column& c, const Counts* counts, const Source* sources, const RowStatus* status,
         Output output, void* stream) {
    if (c.rows >= scan_count_limit) return cudaErrorInvalidValue;
    emit_kernel<<<segments::grid(c.rows + 1), segments::kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        c, counts, sources, status, output);
    return cudaGetLastError();
}
}
