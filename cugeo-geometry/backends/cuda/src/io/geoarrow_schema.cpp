// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geoarrow_schema.hpp"
#include <cctype>
#include <cstring>
#include <string_view>

namespace cugeo_geometry_cuda::geoarrow {
namespace {
using namespace std::string_view_literals;
void require(bool condition,cugeo_geometry_cuda_status status,const char* message) { if (!condition) throw Reject{status,message}; }
constexpr uint64_t kMaximumMetadataEntries = 64; // matches cugeo-geometry-cudf's recognizer
constexpr uint64_t kMaximumMetadataText = uint64_t(1) << 24;

struct FieldMetadata {
    bool has_name=false, has_metadata=false;
    std::string_view name, metadata;
};

int32_t read_i32(const char* p) { int32_t value; std::memcpy(&value,p,4); return value; }

// The Arrow C Data metadata blob carries no total length, so every read is
// bounded only by the declared counts; both are capped.
FieldMetadata field_metadata(const char* blob) {
    FieldMetadata out;
    if (!blob) return out;
    const auto entries=read_i32(blob);
    require(entries>=0 && uint64_t(entries)<=kMaximumMetadataEntries,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"malformed Arrow field metadata");
    const char* cursor=blob+4;
    auto text=[&]() {
        const auto length=read_i32(cursor);
        require(length>=0 && uint64_t(length)<=kMaximumMetadataText,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"malformed Arrow field metadata");
        std::string_view value(cursor+4,size_t(length)); cursor+=4+length; return value;
    };
    for (int32_t i=0;i<entries;++i) {
        const auto key=text(); const auto value=text();
        if (key=="ARROW:extension:name"sv) {
            require(!out.has_name,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"duplicate ARROW:extension:name");
            out.has_name=true; out.name=value;
        } else if (key=="ARROW:extension:metadata"sv) {
            require(!out.has_metadata,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"duplicate ARROW:extension:metadata");
            out.has_metadata=true; out.metadata=value;
        }
    }
    return out;
}

// Strict RFC 8259 JSON reader: the extension metadata must be one well-formed
// object. Only its top-level keys are interpreted.
struct Json {
    std::string_view text; size_t at=0; unsigned depth=0;
    [[noreturn]] static void bad() { throw Reject{CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"malformed GeoArrow extension metadata JSON"}; }
    void space() { while (at<text.size() && (text[at]==' ' || text[at]=='\t' || text[at]=='\n' || text[at]=='\r')) ++at; }
    bool peek(char c) { space(); return at<text.size() && text[at]==c; }
    void expect(char c) { if (!peek(c)) bad(); ++at; }
    std::string_view string() {
        expect('"'); const auto begin=at;
        while (at<text.size() && text[at]!='"') {
            const auto c=static_cast<unsigned char>(text[at]);
            if (c<0x20) bad();
            if (c=='\\') {
                if (++at>=text.size()) bad();
                const char e=text[at];
                if (e=='u') {
                    for (int k=0;k<4;++k) { if (++at>=text.size() || !std::isxdigit(static_cast<unsigned char>(text[at]))) bad(); }
                } else if (!std::strchr("\"\\/bfnrt",e) || !e) bad();
            }
            ++at;
        }
        if (at>=text.size()) bad();
        return text.substr(begin,at++-begin);
    }
    void number() {
        const auto digits=[&] { const auto b=at; while (at<text.size() && text[at]>='0' && text[at]<='9') ++at; if (at==b) bad(); };
        if (text[at]=='-') ++at;
        if (at<text.size() && text[at]=='0') ++at; else digits();
        if (at<text.size() && text[at]=='.') { ++at; digits(); }
        if (at<text.size() && (text[at]=='e' || text[at]=='E')) {
            ++at; if (at<text.size() && (text[at]=='+' || text[at]=='-')) ++at; digits();
        }
    }
    void literal(std::string_view word) { if (text.substr(at,word.size())!=word) bad(); at+=word.size(); }
    void value() {
        space(); if (at>=text.size() || ++depth>64) bad();
        switch (text[at]) {
        case '{': object([&](std::string_view) { value(); }); break;
        case '[': ++at; if (!peek(']')) { do value(); while (peek(',') && ++at); } expect(']'); break;
        case '"': string(); break;
        case 't': literal("true"); break;
        case 'f': literal("false"); break;
        case 'n': literal("null"); break;
        default: if (text[at]=='-' || (text[at]>='0' && text[at]<='9')) number(); else bad();
        }
        --depth;
    }
    template<class F> void object(F member) {
        expect('{');
        if (peek('}')) { ++at; return; }
        do { const auto key=string(); expect(':'); member(key); } while (peek(',') && ++at);
        expect('}');
    }
};

void extension_metadata(std::string_view text) {
    Json json{text};
    json.space(); if (json.at==text.size()) return; // empty metadata
    bool crs=false,crs_type=false,edges=false;
    json.object([&](std::string_view key) {
        if (key=="crs"sv) { require(!crs,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"duplicate GeoArrow crs"); crs=true; json.value(); }
        else if (key=="crs_type"sv) {
            require(!crs_type,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"duplicate GeoArrow crs_type"); crs_type=true;
            json.space(); require(json.peek('"'),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow crs_type must be a string"); json.string();
        } else if (key=="edges"sv) {
            require(!edges,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"duplicate GeoArrow edges"); edges=true;
            require(json.peek('"'),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow edges must be a string");
            require(json.string()=="planar"sv,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"only planar GeoArrow edges are supported");
        } else throw Reject{CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported GeoArrow extension metadata key"};
    });
    json.space(); require(json.at==text.size(),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"malformed GeoArrow extension metadata JSON");
}

bool format_is(const ArrowSchema& s,const char* expected) { return s.format && std::strcmp(s.format,expected)==0; }
std::string_view name_of(const ArrowSchema& s) { return s.name ? std::string_view(s.name) : std::string_view(); }
void plain_schema(const ArrowSchema& s,int64_t children) {
    require((s.flags&~int64_t(ARROW_FLAG_NULLABLE))==0 && !s.dictionary,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow storage must not be dictionary-encoded or carry flags");
    require(s.n_children==children && (!children || s.children),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow storage child count");
    for (int64_t i=0;i<children;++i) require(s.children[i],CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing GeoArrow child schema");
}
void plain_array(const ArrowArray& a,int64_t buffers,int64_t children) {
    require(a.length>=0 && a.offset>=0 && a.offset<=INT64_MAX-a.length,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid ArrowArray length/offset");
    require(a.n_buffers==buffers && a.buffers && a.n_children==children && (!children || a.children) && !a.dictionary,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"ArrowArray does not match its GeoArrow storage type");
    for (int64_t i=0;i<children;++i) require(a.children[i],CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing GeoArrow child array");
}
uint64_t bitmap_bytes(const ArrowArray& a) { return (uint64_t(a.offset)+uint64_t(a.length)+7)/8; }

// Only the top-level array may contain nulls. Requires plain_array(a) first,
// so buffers[0] exists. An unknown count (-1) with a bitmap is proven on the
// device; a bitmap with null_count 0 is trusted, as Arrow specifies.
void no_nulls(const ArrowArray& a,Recognized& out) {
    require(a.null_count>=-1,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid ArrowArray null_count");
    if (!a.buffers[0] || a.length==0 || a.null_count==0) return;
    require(a.null_count==-1,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"nested GeoArrow arrays must not contain nulls");
    auto& unknown=out.unknown_validity;
    require(unknown.count<8,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"too many GeoArrow validity bitmaps");
    const auto* bits=static_cast<const uint8_t*>(a.buffers[0]);
    out.spans.add(bits,bitmap_bytes(a),1,1);
    unknown.items[unknown.count++]={bits,uint64_t(a.offset),uint64_t(a.length)};
}

void coordinates(const ArrowSchema& s,const ArrowArray& a,Recognized& out) {
    auto& c=out.column; auto& spans=out.spans;
    const uint64_t first=uint64_t(a.offset),count=uint64_t(a.length);
    uint32_t dimension=CUGEO_GEOMETRY_CUDA_XY,ordinates=2;
    const ArrowSchema* children[4]{};
    if (format_is(s,"+s")) {
        require(s.n_children>=2 && s.n_children<=4,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow coordinate struct needs 2 to 4 children");
        plain_schema(s,s.n_children); plain_array(a,1,s.n_children); no_nulls(a,out);
        ordinates=uint32_t(s.n_children);
        std::string_view names[4];
        for (uint32_t k=0;k<ordinates;++k) { children[k]=s.children[k]; names[k]=name_of(*children[k]); }
        const bool xy=names[0]=="x"sv && names[1]=="y"sv;
        if (xy && ordinates==2) dimension=CUGEO_GEOMETRY_CUDA_XY;
        else if (xy && ordinates==3 && names[2]=="z"sv) dimension=CUGEO_GEOMETRY_CUDA_XYZ;
        else if (xy && ordinates==3 && names[2]=="m"sv) dimension=CUGEO_GEOMETRY_CUDA_XYM;
        else if (xy && ordinates==4 && names[2]=="z"sv && names[3]=="m"sv) dimension=CUGEO_GEOMETRY_CUDA_XYZM;
        else throw Reject{CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow coordinate struct children must be x,y[,z][,m]"};
        for (uint32_t k=0;k<ordinates;++k) {
            const auto& child=*a.children[k];
            require(format_is(*children[k],"g"),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow ordinates must be float64");
            plain_schema(*children[k],0); plain_array(child,2,0); no_nulls(child,out);
            require(uint64_t(child.length)>=first+count,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow ordinate array is shorter than its struct");
            const auto* data=static_cast<const double*>(child.buffers[1]);
            spans.add(data,uint64_t(child.offset)+uint64_t(child.length),8,1);
            c.ordinate[k]=data ? data+child.offset+first : nullptr;
        }
        c.interleaved=0;
    } else {
        const char* format=s.format ? s.format : "";
        require(std::strncmp(format,"+w:",3)==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow coordinates must be a struct or fixed_size_list");
        const std::string_view width(format+3);
        plain_schema(s,1); plain_array(a,1,1); no_nulls(a,out);
        const auto& child_schema=*s.children[0];
        require(format_is(child_schema,"g"),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow ordinates must be float64");
        plain_schema(child_schema,0);
        const auto child_name=name_of(child_schema);
        if (width=="2"sv) { dimension=CUGEO_GEOMETRY_CUDA_XY; ordinates=2; }
        else if (width=="4"sv) { dimension=CUGEO_GEOMETRY_CUDA_XYZM; ordinates=4; }
        else if (width=="3"sv && child_name=="xyz"sv) { dimension=CUGEO_GEOMETRY_CUDA_XYZ; ordinates=3; }
        else if (width=="3"sv && child_name=="xym"sv) { dimension=CUGEO_GEOMETRY_CUDA_XYM; ordinates=3; }
        else throw Reject{CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow interleaved coordinates need width 2/4 or a 3-wide xyz/xym child"};
        const auto& child=*a.children[0];
        plain_array(child,2,0); no_nulls(child,out);
        require(uint64_t(child.length)/ordinates>=first+count,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow interleaved values are shorter than their list");
        const auto* data=static_cast<const double*>(child.buffers[1]);
        spans.add(data,uint64_t(child.offset)+uint64_t(child.length),8,1);
        c.values=data ? data+child.offset+first*ordinates : nullptr;
        c.interleaved=1;
    }
    c.dimension=dimension; c.ordinates=ordinates;
    for (uint32_t k=0;k<ordinates;++k) c.slot[k]=k;
    if (dimension==CUGEO_GEOMETRY_CUDA_XYM) c.slot[2]=3;
    c.coordinates=count;
}

// Extension type -> {family code, list depth}.
bool native_family(std::string_view name,uint32_t& family,uint32_t& depth) {
    struct Entry { std::string_view name; uint32_t family,depth; };
    static constexpr Entry entries[]={{"geoarrow.point",1,0},{"geoarrow.linestring",2,1},{"geoarrow.polygon",3,2},
        {"geoarrow.multipoint",4,1},{"geoarrow.multilinestring",5,2},{"geoarrow.multipolygon",6,3}};
    for (const auto& entry:entries) if (name==entry.name) { family=entry.family; depth=entry.depth; return true; }
    return false;
}

} // namespace

void Spans::add(const void* pointer,uint64_t elements,uint64_t element_bytes,uint64_t alignment) {
    if (!elements) return;
    require(element_bytes && elements<=UINT64_MAX/element_bytes,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow buffer extent overflows");
    const uint64_t bytes=elements*element_bytes;
    require(pointer,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"missing GeoArrow buffer");
    require(reinterpret_cast<uintptr_t>(pointer)%alignment==0,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"misaligned GeoArrow buffer");
    require(count<32,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"too many GeoArrow buffers");
    items[count++]={pointer,bytes};
}

Recognized recognize(const ArrowSchema& schema,const ArrowArray& array) {
    const auto metadata=field_metadata(schema.metadata);
    require(metadata.has_name,CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"field has no ARROW:extension:name; only GeoArrow extension types are importable");
    const auto name=metadata.name;
    if (metadata.has_metadata) extension_metadata(metadata.metadata);
    Recognized out; auto& c=out.column; auto& spans=out.spans;
    require(array.length>=0 && uint64_t(array.length)<(uint64_t(1)<<56),CUGEO_GEOMETRY_CUDA_CAPACITY,"GeoArrow row count exceeds the importer's 2^56-row domain");
    c.rows=uint64_t(array.length);
    if (name=="geoarrow.wkb"sv) {
        require(!format_is(schema,"vz"),CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"GeoArrow binary_view WKB is not supported");
        require(format_is(schema,"z") || format_is(schema,"Z"),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"geoarrow.wkb storage must be binary or large_binary");
        plain_schema(schema,0); plain_array(array,3,0);
        require(array.null_count>=-1,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid ArrowArray null_count");
        out.wkb=true; out.wkb_width=format_is(schema,"Z") ? 8 : 4;
        c.validity=static_cast<const uint8_t*>(array.buffers[0]); c.validity_bit_offset=uint64_t(array.offset);
        if (c.validity && c.rows) spans.add(c.validity,bitmap_bytes(array),1,1);
        const auto* offsets=static_cast<const uint8_t*>(array.buffers[1]);
        if (c.rows) spans.add(offsets,uint64_t(array.offset)+c.rows+1,out.wkb_width,out.wkb_width);
        out.wkb_offsets=offsets ? offsets+uint64_t(array.offset)*out.wkb_width : nullptr;
        out.wkb_payload=static_cast<const uint8_t*>(array.buffers[2]);
        return out;
    }
    uint32_t family=0,depth=0;
    require(native_family(name,family,depth),CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"unsupported extension type; expected a native GeoArrow family or geoarrow.wkb");
    c.family=family; c.depth=depth;
    const ArrowSchema* s=&schema; const ArrowArray* a=&array;
    for (uint32_t level=0;level<depth;++level) {
        uint32_t width=0;
        if (format_is(*s,"+l")) width=4;
        else if (format_is(*s,"+L")) width=8;
        else if (format_is(*s,"+vl") || format_is(*s,"+vL")) throw Reject{CUGEO_GEOMETRY_CUDA_UNSUPPORTED,"GeoArrow list views are not supported"};
        else throw Reject{CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"GeoArrow storage does not match its extension type"};
        plain_schema(*s,1); plain_array(*a,2,1);
        if (level) no_nulls(*a,out);
        else {
            require(a->null_count>=-1,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid ArrowArray null_count");
            c.validity=static_cast<const uint8_t*>(a->buffers[0]); c.validity_bit_offset=uint64_t(a->offset);
            out.present=c.rows && (!c.validity || a->null_count<0 || uint64_t(a->null_count)<c.rows);
            if (c.validity && a->length) spans.add(c.validity,bitmap_bytes(*a),1,1);
        }
        const auto* offsets=static_cast<const uint8_t*>(a->buffers[1]);
        if (a->length) spans.add(offsets,uint64_t(a->offset)+uint64_t(a->length)+1,width,width);
        c.widths[level]=width;
        c.offsets[level]=offsets ? offsets+uint64_t(a->offset)*width : nullptr;
        c.lengths[level]=uint64_t(a->children[0]->length);
        s=s->children[0]; a=a->children[0];
    }
    if (!depth) {
        // The top-level coordinate array's own nulls are the row validity;
        // coordinates() checks its buffers before this reads buffers[0].
        require(array.null_count>=-1,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"invalid ArrowArray null_count");
        ArrowArray top=array; top.null_count=0;
        coordinates(*s,top,out);
        c.validity=static_cast<const uint8_t*>(array.buffers[0]);
        c.validity_bit_offset=uint64_t(array.offset);
        if (c.validity && c.rows) spans.add(c.validity,bitmap_bytes(array),1,1);
        out.present=c.rows && (!c.validity || array.null_count<0 || uint64_t(array.null_count)<c.rows);
    } else coordinates(*s,*a,out);
    return out;
}
}
