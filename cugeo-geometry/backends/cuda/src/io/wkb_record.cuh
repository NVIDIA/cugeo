// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "wkb_decode.h"
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {
__device__ __forceinline__ bool valid(const uint8_t* bitmap,uint64_t bit) {
    return !bitmap || ((bitmap[bit>>3]>>(bit&7))&1u);
}
__host__ __device__ __forceinline__ uint32_t u32(const uint8_t* p,uint8_t order) {
    return order ? uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24)
                 : (uint32_t(p[0])<<24)|(uint32_t(p[1])<<16)|(uint32_t(p[2])<<8)|uint32_t(p[3]);
}
__device__ __forceinline__ uint64_t bswap64(uint64_t value) {
    const uint32_t lo=__byte_perm(uint32_t(value),0,0x0123),hi=__byte_perm(uint32_t(value>>32),0,0x0123);
    return (uint64_t(lo)<<32)|hi;
}
__device__ __forceinline__ uint64_t bytes_le(const uint8_t* p) {
    uint64_t bits=0;
#pragma unroll
    for (unsigned i=0;i<8;++i) bits|=uint64_t(p[i])<<(8*i);
    return bits;
}
__device__ __forceinline__ bool wkb_same_xy(uint64_t ax,uint64_t ay,uint64_t bx,uint64_t by) {
    return ax==bx && ay==by;
}
__device__ __forceinline__ uint64_t word(const uint8_t* p) {
    return __ldg(reinterpret_cast<const unsigned long long*>(p));
}
// Loads the 16 bytes at payload+offset as two IEEE binary64 bit patterns in
// the record's byte order. Coordinates in WKB are almost never 8-byte aligned
// (the first ordinate of a Polygon ring sits 13 bytes into its record), so a
// direct double load is not an option. When every covering aligned word lies
// inside the declared payload span, the pair is assembled from two or three
// aligned 8-byte loads with funnel shifts; otherwise it falls back to byte
// loads. Both paths return identical bits (the GPU is little-endian).
__device__ __forceinline__ void load_pair(const uint8_t* payload,uint64_t payload_bytes,uint64_t offset,
                                          uint8_t order,uint64_t& first,uint64_t& second) {
    const uint64_t misalignment=reinterpret_cast<uintptr_t>(payload+offset)&7u;
    const uint64_t words=misalignment ? 24 : 16;
    if (misalignment<=offset && offset-misalignment<=payload_bytes &&
        words<=payload_bytes-(offset-misalignment)) {
        const uint8_t* aligned=payload+(offset-misalignment);
        const uint64_t w0=word(aligned),w1=word(aligned+8);
        if (misalignment) {
            const unsigned shift=unsigned(misalignment)*8;const uint64_t w2=word(aligned+16);
            first=(w0>>shift)|(w1<<(64-shift));second=(w1>>shift)|(w2<<(64-shift));
        } else { first=w0;second=w1; }
    } else { first=bytes_le(payload+offset);second=bytes_le(payload+offset+8); }
    if (!order) { first=bswap64(first);second=bswap64(second); }
}
__device__ __forceinline__ double f64(const uint8_t* p,uint8_t order) {
    const uint64_t bits=bytes_le(p);
    return __longlong_as_double(static_cast<long long>(order ? bits : bswap64(bits)));
}
__device__ __forceinline__ double as_double(uint64_t bits) {
    return __longlong_as_double(static_cast<long long>(bits));
}
__device__ __forceinline__ bool take(uint64_t& cursor,uint64_t end,uint64_t bytes) {
    if (cursor>end || bytes>end-cursor) return false; cursor+=bytes; return true;
}
__host__ __device__ __forceinline__ unsigned ordinates(unsigned dimension) {
    return 2u+(dimension&1u)+(dimension>>1);
}

// The call boundary protects big-endian EWKB Z type words from losing bit 31
// under nvcc 13.1.115 -O3 on sm_89, which decodes Z as XY and mismatches
// member dimensions. Remove only when the big-endian EWKB dimension and
// rejected-family cases in tests/io/wkb_decode.cu and
// tests/io/wkb_decode_differential.cu pass with this function force-inlined
// on supported compiler/GPU combinations. This is distinct from count_overflow.
struct WkbType { uint32_t family,dimension,srid_bytes,status; };
__device__ __noinline__ WkbType wkb_type(uint32_t type) {
    const uint32_t srid_bytes=(type&0x20000000u) ? 4u : 0u,base=type&0x1fffffffu;
    if (base>=1000 && base<4000) {
        if (type&0xc0000000u) return {0,0,0,CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_DIMENSION};
        const uint32_t family=base%1000;
        if (family<1 || family>7) return {0,0,0,CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_FAMILY};
        return {family,base/1000,srid_bytes,0};
    }
    if (base<1 || base>7) return {0,0,0,CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_FAMILY};
    return {base,(type>>31)|(((type>>30)&1u)<<1),srid_bytes,0};
}
// PostGIS's clamp_srid: a nonpositive SRID is 0 and one past SRID_MAXIMUM
// (999999) folds into the reserved range above SRID_USER_MAXIMUM (998999).
__device__ __forceinline__ int32_t clamp_srid(int32_t srid) {
    if (srid<=0) return 0;
    return srid>999999 ? 999000+srid%999 : srid;
}
// The caller has bounded the root SRID span before selecting its effective label.
__device__ __forceinline__ int32_t effective_srid(const uint8_t* encoded,uint8_t order,
                                                uint32_t srid_bytes,int32_t column_srid,uint32_t flags) {
    int32_t record_srid=srid_bytes ? int32_t(u32(encoded,order)) :
        (flags&(CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID|CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID) ? 0 : column_srid);
    if (flags&CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID) record_srid=clamp_srid(record_srid);
    return flags&CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID ? column_srid : record_srid;
}
// A record whose effective SRID differs from the column's, unless the records label the column.
__device__ __forceinline__ bool srid_mismatch(int32_t srid,int32_t column_srid,uint32_t flags) {
    if (flags&CUGEO_GEOMETRY_CUDA_CPP_WKB_PER_VALUE_SRID) return srid<0 || srid>999999;
    return !(flags&CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID) && srid!=column_srid;
}
// Family of a well-formed type word, host and device (failure summary only).
__host__ __device__ __forceinline__ uint32_t type_family(uint32_t type) {
    const uint32_t base=type&0x1fffffffu;
    return base>=1000 && base<4000 ? base%1000 : base;
}
// The call boundary protects big-endian counts from losing bit 31 under
// nvcc 13.2.86 -O3 on sm_103: a MultiLineString(1) containing a big-endian
// LineString with count 0xff000003 must report COUNT_OVERFLOW, not TRUNCATED.
// Remove only when the nested count-boundary cases in tests/io/wkb_states.cu
// and the root count-overflow case in tests/io/wkb_decode.cu pass with this
// check force-inlined on supported compiler/GPU combinations. The EWKB type-word
// regression does not establish this count check's safety.
__device__ __noinline__ bool count_overflow(uint32_t count) { return count>0x7fffffffu; }
__device__ __forceinline__ unsigned classify_point(const uint8_t* payload,uint64_t first,uint8_t order,
                                                   unsigned) {
    const double x=f64(payload+first,order),y=f64(payload+first+8,order);
    if (isnan(x) && isnan(y)) return 1u;
    return isfinite(x) && isfinite(y) ? 0u : 2u;
}
}
