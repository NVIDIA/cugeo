// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host row-serial oracle for the device WKB decoder contract
// (cugeo_geometry_cuda_cuda_wkb_column_desc in cugeo/geometry/cuda/cuda_interop.h). It is written
// independently of src/io/wkb_decode.cu: a recursive-descent parse per row,
// then the region/point layout, with the same precedence the contract states
// (structure in walk order, MultiPoint member coordinates after the trailing-
// byte check, then ring closure, then vertex finiteness). Every output byte of
// a decode that is not rejected at column level (CUGEO_GEOMETRY_CUDA_ANY mixing Point with
// region families, or projecting a GeometryCollection column with Z or M to
// XY) is predicted, including the layout of rows that fail after their
// structure was admitted. A CUGEO_GEOMETRY_CUDA_ANY column with a GeometryCollection row is
// WKB storage: each admitted record without its root SRID word.
#pragma once
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace wkb_oracle {

struct Column {
    const uint8_t* payload=nullptr;uint64_t payload_bytes=0;
    std::vector<int64_t> offsets;          // rows+1, as the decoder sees them
    std::vector<uint8_t> validity;         // Arrow bitmap, empty = all valid
    uint64_t bit_offset=0;
    uint32_t kind=CUGEO_GEOMETRY_CUDA_REGION;
    bool project_xy=false;                 // CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY
    int32_t srid=0;                        // identity.srid
    bool postgis_srid=false;               // CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID: absent SRID is 0
    uint64_t rows() const { return offsets.empty() ? 0 : offsets.size()-1; }
};

struct Result {
    bool column_rejected=false;            // refused before any layout (above)
    uint32_t kind=CUGEO_GEOMETRY_CUDA_POINT;             // chosen layout, or CUGEO_GEOMETRY_CUDA_WKB
    std::vector<uint8_t> row_status;
    std::vector<int32_t> row_srid;
    uint32_t family_mask=0,axes_mask=0;
    int32_t srid_min=INT32_MAX,srid_max=INT32_MIN;
    uint64_t first_point_row=UINT64_MAX,first_region_row=UINT64_MAX;
    uint64_t failed_rows=0,first_row=UINT64_MAX;uint32_t first_status=0,first_family=0;
    uint64_t parts=0,rings=0,vertices=0;
    std::vector<double> coordinates;
    std::vector<uint8_t> states,dimensions,families;
    std::vector<uint64_t> row_parts,part_rings,ring_coordinates;
    std::vector<uint64_t> wkb_offsets;     // CUGEO_GEOMETRY_CUDA_WKB: rows+1 payload offsets
    std::vector<uint8_t> payload;
};

namespace detail {
using Vertex=std::array<double,4>;
using Sequence=std::vector<Vertex>;
// An EMPTY member of a multi geometry is a Part with no sequence.
struct Part { std::vector<Sequence> sequences; };
struct Row {
    uint8_t status=CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL;
    bool admitted=false;                   // structure admitted by the scan
    int32_t srid=0;bool srid_reported=false;uint32_t family=0,dimension=CUGEO_GEOMETRY_CUDA_XY;
    std::vector<Part> parts;               // region layout
    Vertex point{0,0,0,0};uint8_t point_state=CUGEO_GEOMETRY_CUDA_NULL;
    bool closure_failed=false;bool nonfinite=false;
};
struct Type { uint32_t family=0,dimension=0,srid=0; uint8_t status=0; };
inline Type parse_type(uint32_t word) {
    Type t;
    const bool z=word&0x80000000u,m=word&0x40000000u,s=word&0x20000000u;
    const uint32_t base=word&0x1fffffffu;t.srid=s ? 1u : 0u;
    if (base>=1000 && base<4000) {
        // The SRID flag may mark an ISO code; Z/M flags restate its dimension.
        if (z || m) { t.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_DIMENSION;return t; }
        if (base%1000<1 || base%1000>7) { t.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_FAMILY;return t; }
        t.family=base%1000;t.dimension=base/1000;return t;
    }
    if (base<1 || base>7) { t.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_FAMILY;return t; }
    t.family=base;t.dimension=(z ? 1u : 0u)|(m ? 2u : 0u);return t;
}
struct Reader {
    const uint8_t* p;uint64_t at,end;
    bool has(uint64_t n) const { return at<=end && n<=end-at; }
    uint32_t u32(bool little) {
        uint32_t v=0;for (unsigned i=0;i<4;++i) v|=uint32_t(p[at+i])<<(8*(little ? i : 3-i));at+=4;return v;
    }
    double f64(bool little) {
        uint64_t v=0;for (unsigned i=0;i<8;++i) v|=uint64_t(p[at+i])<<(8*(little ? i : 7-i));at+=8;
        double d;std::memcpy(&d,&v,8);return d;
    }
};
inline unsigned ordinates(unsigned dimension) { return 2u+(dimension&1u)+(dimension>>1); }
inline Vertex vertex(Reader& r,bool little,unsigned dimension) {
    Vertex v{0,0,0,0};v[0]=r.f64(little);v[1]=r.f64(little);
    if (dimension&1u) v[2]=r.f64(little);
    if (dimension&2u) v[3]=r.f64(little);
    return v;
}
// 0: finite NONEMPTY XY; 1: EMPTY (NaN X and Y, any Z/M);
// 2: NONEMPTY with a NaN or infinite X or Y.
inline unsigned classify(const Vertex& v,unsigned) {
    if (std::isnan(v[0]) && std::isnan(v[1])) return 1u;
    return std::isfinite(v[0]) && std::isfinite(v[1]) ? 0u : 2u;
}
// Reads count coordinate records of the given dimension; false when truncated.
inline bool sequence(Reader& r,bool little,unsigned dimension,uint32_t count,Sequence& out) {
    if (uint64_t(count)>(r.end-r.at)/(uint64_t(ordinates(dimension))*8)) return false;
    for (uint32_t i=0;i<count;++i) out.push_back(vertex(r,little,dimension));
    return true;
}
// Polygon body (ring count already read). Returns 0 or a failure status.
inline uint8_t polygon(Reader& r,bool little,unsigned dimension,uint32_t count,Part& part) {
    for (uint32_t ring=0;ring<count;++ring) {
        if (!r.has(4)) return CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED;
        const uint32_t n=r.u32(little);
        if (n>0x7fffffffu) return CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW;
        if (n<4) return CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS;
        Sequence s;if (!sequence(r,little,dimension,n,s)) return CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED;
        part.sequences.push_back(std::move(s));
    }
    return 0;
}

// The members of a Multi (family 4..6) or GeometryCollection (7) nested in a
// GeometryCollection row, count already read: structure only, depth first,
// by the root multi geometry's member rules. Returns 0 or a failure status.
inline uint8_t members(Reader& r,bool root_little,unsigned dimension,uint32_t family,uint32_t count,bool& mixed) {
    const uint64_t stride=uint64_t(ordinates(dimension))*8;
    for (uint32_t m=0;m<count;++m) {
        if (!r.has(5)) return CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED;
        const uint8_t order=r.p[r.at++];
        if (order>1) return CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER;
        const bool little=order==1;
        const Type child=parse_type(r.u32(little));
        if (child.status) return child.status;
        if (family!=7 && child.family!=family-3) return CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_FAMILY_MISMATCH;
        if (child.srid) return CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_SRID;
        if (child.dimension!=dimension) return CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH;
        mixed=mixed || little!=root_little;
        if (child.family==1) {
            if (!r.has(stride)) return CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED;
            r.at+=stride;continue;
        }
        if (!r.has(4)) return CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED;
        const uint32_t n=r.u32(little);
        if (n>0x7fffffffu) return CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW;
        uint8_t status=0;
        if (child.family==2) {
            if (n==1) return CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS;
            Sequence s;if (!sequence(r,little,dimension,n,s)) return CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED;
        } else if (child.family==3) {
            Part part;status=polygon(r,little,dimension,n,part);
        } else status=members(r,root_little,dimension,child.family,n,mixed);
        if (status) return status;
    }
    return 0;
}

// The ordinate facts of an admitted record body of family: any vertex, an
// unclosed ring, a non-finite XY outside an all-NaN EMPTY Point.
struct Leaves { bool nonempty=false,unclosed=false,nonfinite=false; };
inline void leaves(Reader& r,bool little,unsigned dimension,uint32_t family,Leaves& out) {
    if (family==1) {
        const unsigned kind=classify(vertex(r,little,dimension),dimension);
        out.nonempty=out.nonempty || kind==0;out.nonfinite=out.nonfinite || kind==2;
        return;
    }
    const uint32_t n=r.u32(little);
    if (family==2 || family==3) {
        for (uint32_t ring=0;ring<(family==2 ? 1u : n);++ring) {
            Sequence s;sequence(r,little,dimension,family==2 ? n : r.u32(little),s);
            for (const Vertex& v:s) out.nonfinite=out.nonfinite || !std::isfinite(v[0]) || !std::isfinite(v[1]);
            if (family==3 && std::memcmp(s.front().data(),s.back().data(),2*sizeof(double))!=0) out.unclosed=true;
        }
        out.nonempty=out.nonempty || n>0;
        return;
    }
    for (uint32_t m=0;m<n;++m) {
        const bool member_little=r.p[r.at++]==1;
        const Type child=parse_type(r.u32(member_little));
        leaves(r,member_little,dimension,child.family,out);
    }
}

inline Row parse(const Column& c,uint64_t index) {
    Row row;
    const int64_t start=c.offsets[index],stop=c.offsets[index+1];
    if (start<0 || stop<start || uint64_t(stop)>c.payload_bytes) { row.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS;return row; }
    if (!c.validity.empty()) {
        const uint64_t bit=c.bit_offset+index;
        if (!((c.validity[bit/8]>>(bit%8))&1u)) { row.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL;return row; }
    }
    Reader r{c.payload,uint64_t(start),uint64_t(stop)};
    if (!r.has(5)) { row.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED;return row; }
    const uint8_t order=c.payload[r.at++];
    if (order>1) { row.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER;return row; }
    const bool little=order==1;
    const Type type=parse_type(r.u32(little));
    if (type.status) { row.status=type.status;return row; }
    // CUGEO_GEOMETRY_CUDA_ANY admits a GeometryCollection row by its structure alone; it
    // adds no parts to the layout.
    if (type.family==7 && c.kind!=CUGEO_GEOMETRY_CUDA_ANY) { row.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION;return row; }
    if ((c.kind==CUGEO_GEOMETRY_CUDA_POINT && type.family!=1) || (c.kind==CUGEO_GEOMETRY_CUDA_REGION && type.family==1)) {
        row.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED;return row;
    }
    int32_t srid=c.postgis_srid ? 0 : c.srid;
    if (type.srid) {
        if (!r.has(4)) { row.status=CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED;return row; }
        srid=int32_t(r.u32(little));
    }
    const unsigned dimension=type.dimension;const uint64_t stride=uint64_t(ordinates(dimension))*8;
    bool mixed=false,member_nonfinite=false;
    auto fail=[&](uint8_t status) { row.status=status;row.parts.clear();return row; };
    auto srid_mismatch=[&] { row.srid=srid;row.srid_reported=true;return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH); };
    if (type.family==1) {
        if (!r.has(stride)) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
        row.point=vertex(r,little,dimension);
        if (r.at!=r.end) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES);
        if (srid!=c.srid) return srid_mismatch();
    } else {
        if (!r.has(4)) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
        const uint32_t primary=r.u32(little);
        if (primary>0x7fffffffu) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW);
        if (type.family==2) {
            if (primary==1) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS);
            Part part;Sequence s;
            if (!sequence(r,little,dimension,primary,s)) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
            if (primary) { part.sequences.push_back(std::move(s));row.parts.push_back(std::move(part)); }
        } else if (type.family==3) {
            Part part;
            if (const uint8_t status=polygon(r,little,dimension,primary,part)) return fail(status);
            if (primary) row.parts.push_back(std::move(part));
        } else if (type.family==7) {
            if (const uint8_t status=members(r,little,dimension,7,primary,mixed)) return fail(status);
        } else {
            const uint32_t member_family=type.family-3;
            for (uint32_t m=0;m<primary;++m) {
                if (!r.has(5)) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
                const uint8_t member_order=c.payload[r.at++];
                if (member_order>1) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER);
                const bool member_little=member_order==1;
                const Type child=parse_type(r.u32(member_little));
                if (child.status) return fail(child.status);
                if (child.family!=member_family) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_FAMILY_MISMATCH);
                if (child.srid) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_SRID);
                if (child.dimension!=dimension) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH);
                mixed=mixed || member_order!=order;
                if (member_family==1) {
                    if (!r.has(stride)) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
                    const Vertex v=vertex(r,member_little,dimension);
                    const unsigned kind=classify(v,dimension);
                    member_nonfinite=member_nonfinite || kind==2;
                    Part part;if (kind==0) part.sequences.push_back({v});
                    row.parts.push_back(std::move(part));
                    continue;
                }
                if (!r.has(4)) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
                const uint32_t count=member_little ? r.u32(true) : r.u32(false);
                if (count>0x7fffffffu) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW);
                Part part;
                if (member_family==2) {
                    if (count==1) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS);
                    Sequence s;if (!sequence(r,member_little,dimension,count,s)) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED);
                    if (count) part.sequences.push_back(std::move(s));
                } else if (const uint8_t status=polygon(r,member_little,dimension,count,part)) return fail(status);
                row.parts.push_back(std::move(part));
            }
        }
        if (r.at!=r.end) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES);
        if (srid!=c.srid) return srid_mismatch();
        if (member_nonfinite) return fail(CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE);
    }
    row.admitted=true;row.srid=srid;row.family=type.family;row.dimension=dimension;
    row.status=mixed ? CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN : little ? CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN : CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN;
    return row;
}
}

inline Result decode(const Column& c) {
    using namespace detail;
    Result out;const uint64_t rows=c.rows();
    std::vector<Row> parsed;parsed.reserve(rows);
    for (uint64_t i=0;i<rows;++i) parsed.push_back(parse(c,i));
    out.row_status.resize(rows);out.row_srid.resize(rows);
    for (uint64_t i=0;i<rows;++i) {
        const Row& row=parsed[i];out.row_status[i]=row.status;
        out.row_srid[i]=row.admitted || row.srid_reported ? row.srid : 0;
        if (row.admitted) {
            if (row.family==1) out.first_point_row=std::min(out.first_point_row,i);
            else out.first_region_row=std::min(out.first_region_row,i);
            out.family_mask|=1u<<(row.family-1);out.axes_mask|=1u<<row.dimension;
            out.srid_min=std::min(out.srid_min,row.srid);out.srid_max=std::max(out.srid_max,row.srid);
        } else if (row.status==CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL) {
            out.axes_mask|=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;  // a NULL row is XY and has no family
        }
    }
    uint32_t kind=c.kind;
    if (kind==CUGEO_GEOMETRY_CUDA_ANY && (out.family_mask&CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION)) {
        if (c.project_xy && out.axes_mask!=CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) { out.column_rejected=true;return out; }
        out.kind=CUGEO_GEOMETRY_CUDA_WKB;
        out.states.resize(rows);out.dimensions.resize(rows);out.families.resize(rows);out.wkb_offsets.push_back(0);
        for (uint64_t i=0;i<rows;++i) {
            const Row& row=parsed[i];
            out.states[i]=CUGEO_GEOMETRY_CUDA_NULL;out.dimensions[i]=CUGEO_GEOMETRY_CUDA_XY;out.families[i]=0;
            if (row.admitted) {
                const uint64_t start=uint64_t(c.offsets[i]),stop=uint64_t(c.offsets[i+1]);
                const bool little=c.payload[start]==1;
                Reader r{c.payload,start+1,stop};
                const uint32_t word=r.u32(little);
                if (word&0x20000000u) r.at+=4;
                const uint64_t body=r.at;
                Leaves facts;leaves(r,little,row.dimension,row.family,facts);
                if (facts.unclosed) out.row_status[i]=CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED;
                else if (facts.nonfinite) out.row_status[i]=CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE;
                else {
                    out.states[i]=facts.nonempty ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_EMPTY;
                    out.dimensions[i]=uint8_t(row.dimension);out.families[i]=uint8_t(row.family);
                    const uint32_t type=word&~0x20000000u;
                    out.payload.push_back(c.payload[start]);
                    for (unsigned b=0;b<4;++b) out.payload.push_back(uint8_t(type>>(8*(little ? b : 3-b))));
                    out.payload.insert(out.payload.end(),c.payload+body,c.payload+stop);
                }
            }
            out.wkb_offsets.push_back(out.payload.size());
        }
    } else if (kind==CUGEO_GEOMETRY_CUDA_ANY) {
        const bool points=out.family_mask&CUGEO_GEOMETRY_CUDA_FAMILY_POINT,regions=out.family_mask&~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
        if (points && regions) { out.column_rejected=true;return out; }
        kind=regions ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
    }
    if (out.kind!=CUGEO_GEOMETRY_CUDA_WKB) {
        out.kind=kind;
        out.states.resize(rows);out.dimensions.resize(rows);
    }
    if (out.kind==CUGEO_GEOMETRY_CUDA_POINT) {
        out.vertices=rows;out.coordinates.assign(4*rows,0.0);
        for (uint64_t i=0;i<rows;++i) {
            Row& row=parsed[i];
            if (!row.admitted) { out.states[i]=CUGEO_GEOMETRY_CUDA_NULL;out.dimensions[i]=CUGEO_GEOMETRY_CUDA_XY;continue; }
            out.dimensions[i]=uint8_t(row.dimension);
            // A Point-layout row keeps any XY; only region-layout XY must be finite.
            if (classify(row.point,row.dimension)!=1) {
                out.states[i]=CUGEO_GEOMETRY_CUDA_NONEMPTY;for (unsigned a=0;a<4;++a) out.coordinates[4*i+a]=row.point[a];
            } else {
                out.states[i]=CUGEO_GEOMETRY_CUDA_EMPTY;
            }
        }
    } else if (out.kind==CUGEO_GEOMETRY_CUDA_REGION) {
        out.families.resize(rows);out.row_parts.push_back(0);
        // A NULL row takes the lowest family of the column's evidence (Polygon
        // when no row has one), so the layout determines that evidence.
        const uint32_t evidence=out.family_mask ? out.family_mask : uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON);
        uint8_t null_family=1;
        while (!(evidence>>(null_family-1)&1u)) ++null_family;
        for (uint64_t i=0;i<rows;++i) {
            Row& row=parsed[i];
            if (!row.admitted) {
                out.states[i]=CUGEO_GEOMETRY_CUDA_NULL;out.dimensions[i]=CUGEO_GEOMETRY_CUDA_XY;out.families[i]=null_family;
                out.row_parts.push_back(out.parts);continue;
            }
            out.families[i]=uint8_t(row.family);out.dimensions[i]=uint8_t(row.dimension);
            bool closure=true,finite=true;const uint64_t first_vertex=out.vertices;
            for (const Part& part:row.parts) {
                out.part_rings.push_back(out.rings);++out.parts;
                for (const Sequence& s:part.sequences) {
                    out.ring_coordinates.push_back(out.vertices);++out.rings;
                    if ((row.family==3 || row.family==6) &&
                        std::memcmp(s.front().data(),s.back().data(),2*sizeof(double))!=0) closure=false;
                    for (const Vertex& v:s) {
                        for (unsigned a=0;a<4;++a) out.coordinates.push_back(v[a]);
                        finite=finite && std::isfinite(v[0]) && std::isfinite(v[1]);++out.vertices;
                    }
                }
            }
            out.states[i]=out.vertices==first_vertex ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY;
            if (!closure) out.row_status[i]=CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED;
            else if (!finite) out.row_status[i]=CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE;
            out.row_parts.push_back(out.parts);
        }
        out.part_rings.push_back(out.rings);out.ring_coordinates.push_back(out.vertices);
    }
    // The planar projection keeps validation and the observed axes but lays
    // every row out as XY with zero z/m.
    if (c.project_xy) {
        for (auto& dimension:out.dimensions) dimension=CUGEO_GEOMETRY_CUDA_XY;
        for (size_t v=0;v<out.coordinates.size();v+=4) out.coordinates[v+2]=out.coordinates[v+3]=0.0;
    }
    for (uint64_t i=0;i<rows;++i) {
        const uint8_t status=out.row_status[i];
        if (status<CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE) continue;
        if (!out.failed_rows++) {
            out.first_row=i;out.first_status=status;
            if (status==CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION) out.first_family=7;
            else if (status==CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED) {
                const uint64_t start=uint64_t(c.offsets[i]);const bool little=c.payload[start]==1;
                uint32_t word=0;for (unsigned b=0;b<4;++b) word|=uint32_t(c.payload[start+1+b])<<(8*(little ? b : 3-b));
                out.first_family=parse_type(word).family;
            }
        }
    }
    return out;
}
}
