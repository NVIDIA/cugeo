// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "wkb_walk.cuh"

namespace cugeo_geometry_cuda::wkb {
enum class LeafStep { Leaf, End, Error };

// Payload-relative WKB/EWKB span including the leaf header and any SRID word.
// family is Point (1), LineString (2) or Polygon (3); dimension is CUGEO_GEOMETRY_CUDA_XY
// through CUGEO_GEOMETRY_CUDA_XYZM. occupied includes producer-claimed NaN Points. body
// starts after the verified header and optional SRID word.
struct Leaf {
    uint64_t first=0,last=0;
    uint32_t family=0,dimension=0;
    uint8_t order=0;
    bool occupied=false;
    uint64_t body=0;
};

namespace {
struct LeafPolicy:PrivatePolicy {
    Leaf found{};
    uint64_t body=0;
    __device__ void header(uint64_t first,uint32_t,unsigned,uint32_t srid,bool,uint8_t) {
        body=first+5+srid;
    }
    __device__ void component(uint64_t first,uint64_t last,uint32_t family,bool occupied) {
        found={first,last,family,0,0,occupied,body};
    }
};

// Borrows an immutable private WKB view certified by its owning provider.
// begin selects an original row, including indexed/overlapping offset+end
// subspans. Undemanded, UINT64_MAX and NULL rows yield End without reading
// their records. Demanded EMPTY rows retain their typed EMPTY leaves.
// next yields leaves in source order with O(1) state at any nesting depth;
// exhausting a row costs O(record bytes + log(claim count)). No allocation,
// synchronization, CRS decision or coordinate transformation is performed.
// The provider owns demand, stream ordering and storage through the last read.
// Drain to End before accepting a complete row: a later member can fail.
// Error is sticky until begin, status() is a CUGEO_GEOMETRY_CUDA_WKB_ROW_* failure for
// malformed bytes, CUGEO_GEOMETRY_CUDA_CPP_STREAM_EXTRACT_RANGE for a row outside the
// view, or CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL for inconsistent private metadata,
// claims or a pending failure gate. status() is zero after Leaf or End.
class LeafCursor {
    Walk<LeafPolicy> walk_{};
    uint8_t expected_=CUGEO_GEOMETRY_CUDA_NULL;
    bool ended_=true;

public:
    __device__ void begin(cugeo_geometry_cuda_cpp_wkb_view view,uint64_t row,bool demanded=true) {
        walk_={};expected_=CUGEO_GEOMETRY_CUDA_NULL;ended_=true;
        if (!demanded || row==UINT64_MAX) return;
        if (row>=view.rows) { walk_.fail(CUGEO_GEOMETRY_CUDA_CPP_STREAM_EXTRACT_RANGE);return; }
        if ((view.failure && *view.failure) || !view.states || row>=view.states_bytes) {
            walk_.fail(CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);return;
        }
        expected_=view.states[row];
        if (expected_==CUGEO_GEOMETRY_CUDA_NULL) return;
        if (expected_>CUGEO_GEOMETRY_CUDA_NONEMPTY || !view.offsets || !view.families || !view.dimensions ||
            row>=view.families_bytes || row>=view.dimensions_bytes ||
            view.offsets_bytes/8<=row || (!view.ends && view.offsets_bytes/8-row<2)) {
            walk_.fail(CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);return;
        }
        const uint64_t bytes=view.payload_size ? *view.payload_size : view.payload_bytes;
        const uint64_t claims=view.nan_points_count ? *view.nan_points_count : view.nan_points_bytes/8;
        if (bytes>view.payload_bytes || claims>view.nan_points_bytes/8 ||
            (bytes && !view.payload) || (claims && !view.nan_points)) {
            walk_.fail(CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);return;
        }
        const int64_t first=view.offsets[row],last=view.ends ? view.ends[row] : view.offsets[row+1];
        if (first<0 || last<first || uint64_t(last)>bytes) {
            walk_.fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS);return;
        }
        if (last-first<5) { walk_.fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);return; }
        const uint8_t order=view.payload[first];
        if (order>1) { walk_.fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER);return; }
        const auto type=wkb_type(u32(view.payload+first+1,order));
        if (type.status) { walk_.fail(type.status);return; }
        if (view.families[row]!=type.family || view.dimensions[row]!=type.dimension) {
            walk_.fail(CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);return;
        }
        walk_.payload=view.payload;walk_.cursor=uint64_t(first);walk_.end=uint64_t(last);
        walk_.dimension=type.dimension;walk_.stride=8*ordinates(type.dimension);
        walk_.pending=1;walk_.exceptions=view.nan_points;
        walk_.next=cugeo_geometry_cuda_cpp_wkb_claim_begin(view,uint64_t(first));
        walk_.last=cugeo_geometry_cuda_cpp_wkb_claim_begin(view,uint64_t(last));
        ended_=false;
    }

    __device__ uint32_t status() const { return walk_.state; }

    __device__ LeafStep next(Leaf& output) {
        if (walk_.state) return LeafStep::Error;
        if (ended_) return LeafStep::End;
        walk_.found={};
        bool mixed=false;
        while (walk_.leaves || walk_.pending) {
            if (!walk_.member(0,mixed)) return LeafStep::Error;
            if (walk_.unclosed) { walk_.fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED);return LeafStep::Error; }
            if (!walk_.claims_valid) { walk_.fail(CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);return LeafStep::Error; }
            if (walk_.found.family) break;
        }
        if (!walk_.leaves && !walk_.pending) {
            if (walk_.cursor!=walk_.end) {
                walk_.fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES);return LeafStep::Error;
            }
            if (walk_.next!=walk_.last || expected_!=(walk_.nonempty ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY)) {
                walk_.fail(CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);return LeafStep::Error;
            }
            ended_=true;
        }
        if (!walk_.found.family) return LeafStep::End;
        output=walk_.found;output.dimension=walk_.dimension;output.order=walk_.payload[output.first];
        return LeafStep::Leaf;
    }
};
}
}
