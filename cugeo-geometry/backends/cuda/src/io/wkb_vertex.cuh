// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "wkb_leaf.cuh"

namespace cugeo_geometry_cuda::wkb {
enum class SequenceStep { Sequence, End, Error };

// Borrowed encoded vertices of one Point, LineString or Polygon ring.
// first is payload-relative. count includes an encoded EMPTY Point's NaNs;
// the owning Leaf's occupied bit decides semantic presence. Extra ordinates
// retain their encoded bit patterns. Storage lives through the last read.
struct VertexSpan {
    const uint8_t* payload=nullptr;
    uint64_t first=0,count=0;
    uint32_t dimension=0;
    uint8_t order=0;

    __device__ uint64_t stride() const { return 8*ordinates(dimension); }
    __device__ bool bits(uint64_t vertex,unsigned axis,uint64_t& value) const {
        if (vertex>=count || axis>=ordinates(dimension)) return false;
        const auto encoded=bytes_le(payload+first+vertex*stride()+axis*8);
        value=order ? encoded : bswap64(encoded);
        return true;
    }
    __device__ bool xy(uint64_t vertex,double& x,double& y) const {
        uint64_t a=0,b=0;
        if (!bits(vertex,0,a) || !bits(vertex,1,b)) return false;
        x=as_double(a);y=as_double(b);return true;
    }
};

namespace {
// Reads sequences only from a Leaf returned by LeafCursor on this immutable
// view. The structural walker owns family, closure, dimension and claim
// validation. Sequences preserve encoded ring boundaries and order, including
// an empty LineString's zero-count sequence. A Polygon with no rings yields
// End. Returned spans remain valid independently of cursor reuse.
class SequenceCursor {
    const uint8_t* payload_=nullptr;
    Leaf leaf_{};
    uint64_t cursor_=0,remaining_=0;
    uint32_t status_=0;
    __device__ bool fail(uint32_t status) { status_=status;return false; }
    __device__ bool count(uint32_t& n) {
        if (!take(cursor_,leaf_.last,4)) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
        n=u32(payload_+cursor_-4,leaf_.order);return true;
    }
public:
    __device__ void begin(cugeo_geometry_cuda_cpp_wkb_view view,Leaf leaf) {
        payload_=view.payload;leaf_=leaf;cursor_=leaf.body;remaining_=0;status_=0;
        const auto bytes=view.payload_size ? *view.payload_size : view.payload_bytes;
        if (!payload_ || bytes>view.payload_bytes || leaf.first>leaf.body || leaf.body>leaf.last ||
            leaf.last>bytes || leaf.family<1 || leaf.family>3 || leaf.dimension>CUGEO_GEOMETRY_CUDA_XYZM || leaf.order>1) {
            fail(CUGEO_GEOMETRY_CUDA_CPP_STREAM_WKB_INTERNAL);return;
        }
        uint32_t n=1;
        if (leaf.family==3 && !count(n)) return;
        remaining_=n;
    }
    __device__ uint32_t status() const { return status_; }
    __device__ uint64_t remaining() const { return remaining_; }
    __device__ SequenceStep next(VertexSpan& out) {
        if (status_) return SequenceStep::Error;
        if (!remaining_) {
            if (cursor_!=leaf_.last) { fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES);return SequenceStep::Error; }
            return SequenceStep::End;
        }
        uint32_t n=1;
        if (leaf_.family!=1 && !count(n)) return SequenceStep::Error;
        const uint64_t first=cursor_,stride=8*ordinates(leaf_.dimension);
        if (uint64_t(n)>(leaf_.last-cursor_)/stride) { fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);return SequenceStep::Error; }
        cursor_+=uint64_t(n)*stride;--remaining_;
        if (!remaining_ && cursor_!=leaf_.last) { fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES);return SequenceStep::Error; }
        out={payload_,first,n,leaf_.dimension,leaf_.order};
        return SequenceStep::Sequence;
    }
};
}
}
