// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Arrow IPC file format (columnar specification, metadata V5) restricted to
// what this experiment persists: one record batch, little-endian, no
// compression and no dictionaries. Field types: Int, FloatingPoint, Binary
// and Utf8 (int32 offsets), FixedSizeBinary, and FixedSizeList of a
// non-nullable Float32 child. The writer lays flatbuffers out front to back,
// so every uoffset points forward. The reader checks every flatbuffer offset
// and buffer range against the file, every buffer's 8-byte alignment in
// memory, and every element count against the record batch body before it
// multiplies, and throws ipc::Malformed on anything else. Column views alias
// the file bytes, which the caller keeps alive and places 8-byte aligned.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ipc {
struct Malformed : std::runtime_error { using std::runtime_error::runtime_error; };
enum Kind : uint8_t { Int=2, Float=3, Binary=4, Utf8=5, FixedBinary=15, FixedList=16 };
// param: Int bit width, Float precision (1 single, 2 double), FixedBinary
// byte width, FixedList list size.
struct Type {
    Kind kind; int32_t param; bool is_signed=false;
    bool operator==(const Type& o) const { return kind==o.kind && param==o.param && is_signed==o.is_signed; }
    uint64_t width() const {
        switch (kind) {
        case Int: return uint64_t(param)/8;
        case Float: return param==2 ? 8 : 4;
        case FixedBinary: return uint64_t(param);
        case FixedList: return 4*uint64_t(param);
        default: return 0;
        }
    }
};
// values: fixed-width elements, or the Binary/Utf8 data bytes; offsets:
// length+1 int32 for Binary/Utf8; validity: an LSB bitmap, null when
// null_count is zero.
struct Column {
    std::string name; Type type; bool nullable=false;
    uint64_t length=0,null_count=0,value_bytes=0;
    const void* values=nullptr; const int32_t* offsets=nullptr; const uint8_t* validity=nullptr;
};

class Builder {
public:
    std::vector<uint8_t> b;
    size_t start=0; // the last table written
    size_t pos() const { return b.size(); }
    void pad(size_t align,size_t rest=0) { while (b.size()%align!=rest) b.push_back(0); }
    void put(const void* p,size_t n) { if (n) b.insert(b.end(),static_cast<const uint8_t*>(p),static_cast<const uint8_t*>(p)+n); }
    template<class T> size_t put(T v) { const auto at=b.size(); put(&v,sizeof v); return at; }
    template<class T> void poke(size_t at,T v) { std::memcpy(b.data()+at,&v,sizeof v); }
    void link(size_t field,size_t target) { poke<uint32_t>(field,uint32_t(target-field)); }
    // A field: id, inline size (0: a uoffset to a later object) and value.
    struct F { int id; int size; uint64_t value; };
    // Writes the vtable, then the table at `start`; returns each field's position.
    std::vector<size_t> table(const std::vector<F>& fields) {
        int slots=0; for (auto& f : fields) slots=std::max(slots,f.id+1);
        std::vector<size_t> order(fields.size()),at(fields.size());
        for (size_t i=0;i<order.size();++i) order[i]=i;
        auto width=[&](size_t i) { return size_t(fields[i].size ? fields[i].size : 4); };
        std::stable_sort(order.begin(),order.end(),[&](size_t x,size_t y) { return width(x)>width(y); });
        size_t size=4;
        for (auto i : order) { size=(size+width(i)-1)/width(i)*width(i); at[i]=size; size+=width(i); }
        pad(2); const auto vtable=put<uint16_t>(uint16_t(4+2*slots)); put<uint16_t>(uint16_t(size));
        std::vector<uint16_t> offsets(slots,0);
        for (size_t i=0;i<fields.size();++i) offsets[fields[i].id]=uint16_t(at[i]);
        for (auto o : offsets) put<uint16_t>(o);
        pad(8); start=pos(); b.resize(start+size,0);
        poke<int32_t>(start,int32_t(start-vtable));
        for (size_t i=0;i<fields.size();++i) {
            at[i]+=start;
            if (fields[i].size) std::memcpy(b.data()+at[i],&fields[i].value,fields[i].size);
        }
        return at;
    }
    size_t string(const std::string& s) { pad(4); const auto at=put<uint32_t>(uint32_t(s.size())); put(s.data(),s.size()); b.push_back(0); return at; }
    size_t structs(const void* p,size_t count,size_t bytes) { pad(8,4); const auto at=put<uint32_t>(uint32_t(count)); put(p,count*bytes); return at; }
    // A vector of `count` uoffsets; element i is at the result + 4 + 4i.
    size_t references(size_t count) { pad(4); const auto at=put<uint32_t>(uint32_t(count)); for (size_t i=0;i<count;++i) put<uint32_t>(0); return at; }
};

inline size_t write_field(Builder& fb,const std::string& name,const Type& type,bool nullable) {
    const auto at=fb.table({{0,0,0},{1,1,uint64_t(nullable)},{2,1,uint64_t(type.kind)},{3,0,0},{5,0,0}});
    const auto self=fb.start;
    fb.link(at[0],fb.string(name));
    if (type.kind==Int) fb.table({{0,4,uint64_t(uint32_t(type.param))},{1,1,uint64_t(type.is_signed)}});
    else if (type.kind==Float) fb.table({{0,2,uint64_t(type.param)}});
    else if (type.kind==FixedBinary || type.kind==FixedList) fb.table({{0,4,uint64_t(uint32_t(type.param))}});
    else fb.table({});
    fb.link(at[3],fb.start);
    const bool list=type.kind==FixedList;
    const auto children=fb.references(list ? 1 : 0);
    fb.link(at[4],children);
    if (list) fb.link(children+4,write_field(fb,"item",Type{Float,1},false));
    return self;
}

enum Endianness : int16_t { Little=0, Big=1 };
// Writes `columns`, all of one length, as a complete Arrow IPC file whose
// schema declares `endianness`; the values are written as given.
inline std::vector<uint8_t> write(const std::vector<Column>& columns,Endianness endianness=Little) {
    std::vector<uint8_t> file{'A','R','R','O','W','1',0,0};
    auto schema=[&](Builder& fb) {
        const auto at=fb.table({{0,2,uint64_t(uint16_t(endianness))},{1,0,0}}); const auto self=fb.start;
        const auto fields=fb.references(columns.size()); fb.link(at[1],fields);
        for (size_t i=0;i<columns.size();++i)
            fb.link(fields+4+4*i,write_field(fb,columns[i].name,columns[i].type,columns[i].nullable));
        return self;
    };
    auto message=[&](uint8_t header_type,uint64_t body,auto&& header) {
        Builder fb; fb.put<uint32_t>(0);
        const auto at=fb.table({{0,2,4},{1,1,header_type},{2,0,0},{3,8,body}});
        fb.link(0,fb.start); fb.link(at[2],header(fb)); fb.pad(8);
        const auto offset=file.size(); const uint32_t prefix[2]{0xFFFFFFFFu,uint32_t(fb.b.size())};
        file.insert(file.end(),reinterpret_cast<const uint8_t*>(prefix),reinterpret_cast<const uint8_t*>(prefix)+8);
        file.insert(file.end(),fb.b.begin(),fb.b.end());
        return offset;
    };
    message(1,0,schema);
    struct Node { int64_t length,nulls; }; struct Buffer { int64_t offset,length; };
    std::vector<Node> nodes; std::vector<Buffer> buffers; std::vector<uint8_t> body;
    auto append=[&](const void* p,uint64_t bytes) {
        buffers.push_back({int64_t(body.size()),int64_t(bytes)});
        if (bytes) body.insert(body.end(),static_cast<const uint8_t*>(p),static_cast<const uint8_t*>(p)+bytes);
        body.resize((body.size()+63)/64*64,0);
    };
    const uint64_t rows=columns.empty() ? 0 : columns[0].length;
    for (auto& c : columns) {
        if (c.length!=rows) throw std::invalid_argument("columns differ in length");
        nodes.push_back({int64_t(c.length),int64_t(c.null_count)});
        append(c.validity,c.null_count ? (c.length+7)/8 : 0);
        if (c.type.kind==Binary || c.type.kind==Utf8) {
            append(c.offsets,4*(c.length+1)); append(c.values,c.value_bytes);
        } else {
            if (c.type.kind==FixedList) { nodes.push_back({int64_t(c.length*c.type.param),0}); append(nullptr,0); }
            append(c.values,c.length*c.type.width());
        }
    }
    const auto block_offset=message(3,body.size(),[&](Builder& fb) {
        const auto at=fb.table({{0,8,rows},{1,0,0},{2,0,0}}); const auto self=fb.start;
        fb.link(at[1],fb.structs(nodes.data(),nodes.size(),sizeof(Node)));
        fb.link(at[2],fb.structs(buffers.data(),buffers.size(),sizeof(Buffer)));
        return self;
    });
    struct Block { int64_t offset; int32_t metadata,pad; int64_t body; };
    const Block block{int64_t(block_offset),int32_t(file.size()-block_offset),0,int64_t(body.size())};
    file.insert(file.end(),body.begin(),body.end());
    const uint32_t eos[2]{0xFFFFFFFFu,0};
    file.insert(file.end(),reinterpret_cast<const uint8_t*>(eos),reinterpret_cast<const uint8_t*>(eos)+8);
    Builder f; f.put<uint32_t>(0);
    const auto footer=f.table({{0,2,4},{1,0,0},{2,0,0},{3,0,0}});
    f.link(0,f.start);
    f.link(footer[1],schema(f));
    f.link(footer[2],f.structs(nullptr,0,sizeof(Block)));
    f.link(footer[3],f.structs(&block,1,sizeof(Block)));
    file.insert(file.end(),f.b.begin(),f.b.end());
    const uint32_t footer_size=uint32_t(f.b.size());
    file.insert(file.end(),reinterpret_cast<const uint8_t*>(&footer_size),reinterpret_cast<const uint8_t*>(&footer_size)+4);
    for (char ch : std::string("ARROW1")) file.push_back(uint8_t(ch));
    return file;
}

// Bounds-checked flatbuffer reader over one buffer.
struct View {
    const uint8_t* p; size_t n;
    void need(bool ok) const { if (!ok) throw Malformed("Arrow IPC flatbuffer offset outside its buffer"); }
    template<class T> T get(size_t at) const { need(at<=n && sizeof(T)<=n-at); T v; std::memcpy(&v,p+at,sizeof v); return v; }
    size_t deref(size_t at) const { const auto o=get<uint32_t>(at); need(o && o<=n-at); return at+o; }
    size_t field(size_t table,int id) const {
        const auto vtable=int64_t(table)-get<int32_t>(table); need(vtable>=0 && size_t(vtable)<n);
        const auto vsize=get<uint16_t>(size_t(vtable));
        if (size_t(4+2*id+2)>vsize) return 0;
        const auto o=get<uint16_t>(size_t(vtable)+4+2*id);
        return o ? table+o : 0;
    }
    template<class T> T scalar(size_t table,int id,T otherwise) const { const auto f=field(table,id); return f ? get<T>(f) : otherwise; }
    size_t ref(size_t table,int id) const { const auto f=field(table,id); need(f!=0); return deref(f); }
    // Element count of the vector at `vector`; its elements start at vector+4.
    uint32_t count(size_t vector,size_t element) const { const auto c=get<uint32_t>(vector); need(c<=(n-vector-4)/element); return c; }
    std::string text(size_t s) const { const auto c=count(s,1); return std::string(reinterpret_cast<const char*>(p+s+4),c); }
};

// Parses a complete Arrow IPC file held in [data, data+size).
inline std::vector<Column> read(const uint8_t* data,uint64_t size) {
    auto fail=[](const char* why) { throw Malformed(why); };
    if (size<20 || std::memcmp(data,"ARROW1",6) || std::memcmp(data+size-6,"ARROW1",6)) fail("not an Arrow IPC file");
    int32_t footer_size; std::memcpy(&footer_size,data+size-10,4);
    if (footer_size<=0 || uint64_t(footer_size)>size-18) fail("Arrow IPC footer size out of range");
    const View f{data+size-10-footer_size,size_t(footer_size)};
    const auto footer=f.deref(0);
    const auto schema=f.ref(footer,1),fields=f.ref(schema,1);
    if (f.scalar<int16_t>(schema,0,Little)!=Little) fail("big-endian Arrow IPC file");
    std::vector<Column> columns(f.count(fields,4));
    for (size_t i=0;i<columns.size();++i) {
        const auto field=f.deref(fields+4+4*i); auto& c=columns[i];
        c.name=f.text(f.ref(field,0)); c.nullable=f.scalar<uint8_t>(field,1,0)!=0;
        c.type.kind=Kind(f.scalar<uint8_t>(field,2,0));
        const auto type=f.ref(field,3);
        if (c.type.kind==Int) {
            c.type.param=f.scalar<int32_t>(type,0,0); c.type.is_signed=f.scalar<uint8_t>(type,1,0)!=0;
            if (c.type.param!=8 && c.type.param!=16 && c.type.param!=32 && c.type.param!=64) fail("unsupported Arrow Int width");
        } else if (c.type.kind==Float) {
            c.type.param=f.scalar<int16_t>(type,0,0);
            if (c.type.param!=1 && c.type.param!=2) fail("unsupported Arrow float precision");
        } else if (c.type.kind==FixedBinary || c.type.kind==FixedList) {
            c.type.param=f.scalar<int32_t>(type,0,0);
            if (c.type.param<=0) fail("nonpositive Arrow fixed size");
        } else if (c.type.kind!=Binary && c.type.kind!=Utf8) fail("unsupported Arrow field type");
        const auto children=f.ref(field,5); const auto child_count=f.count(children,4);
        if (child_count!=(c.type.kind==FixedList ? 1u : 0u)) fail("unexpected Arrow child fields");
        if (child_count) {
            const auto child=f.deref(children+4);
            if (f.scalar<uint8_t>(child,2,0)!=Float || f.scalar<int16_t>(f.ref(child,3),0,0)!=1 || f.scalar<uint8_t>(child,1,0))
                fail("fixed-size list child is not non-nullable Float32");
        }
    }
    struct Block { int64_t offset; int32_t metadata,pad; int64_t body; };
    const auto blocks=f.ref(footer,3);
    if (f.count(blocks,sizeof(Block))!=1) fail("expected exactly one record batch");
    const auto block=f.get<Block>(blocks+4);
    if (block.offset<8 || block.metadata<8 || block.body<0 || uint64_t(block.offset)>size ||
        uint64_t(block.metadata)>size-block.offset || uint64_t(block.body)>size-block.offset-block.metadata)
        fail("record batch block out of range");
    uint32_t prefix[2]; std::memcpy(prefix,data+block.offset,8);
    if (prefix[0]!=0xFFFFFFFFu || uint64_t(prefix[1])+8>uint64_t(block.metadata)) fail("record batch message prefix mismatch");
    const View m{data+block.offset+8,prefix[1]};
    const auto message=m.deref(0);
    if (m.scalar<uint8_t>(message,1,0)!=3) fail("block is not a record batch");
    if (m.scalar<int64_t>(message,3,0)!=block.body) fail("record batch body length differs from its block");
    const auto batch=m.ref(message,2);
    if (m.field(batch,3)) fail("compressed record batches are not supported");
    const auto rows=m.scalar<int64_t>(batch,0,0); if (rows<0) fail("negative record batch length");
    const auto nodes=m.ref(batch,1),buffers=m.ref(batch,2);
    const auto node_count=m.count(nodes,16),buffer_count=m.count(buffers,16);
    const uint8_t* body=data+block.offset+block.metadata; const uint64_t body_size=uint64_t(block.body);
    size_t node=0,buffer=0;
    auto next_node=[&](int64_t* length,int64_t* nulls) {
        if (node>=node_count) fail("missing record batch field node");
        *length=m.get<int64_t>(nodes+4+16*node); *nulls=m.get<int64_t>(nodes+12+16*node); ++node;
    };
    auto next_buffer=[&](uint64_t minimum) -> const uint8_t* {
        if (buffer>=buffer_count) fail("missing record batch buffer");
        const auto offset=m.get<int64_t>(buffers+4+16*buffer),length=m.get<int64_t>(buffers+12+16*buffer); ++buffer;
        if (offset<0 || length<0 || uint64_t(offset)>body_size || uint64_t(length)>body_size-offset || uint64_t(length)<minimum)
            fail("record batch buffer out of range");
        if (reinterpret_cast<uintptr_t>(body+offset)%8) fail("misaligned record batch buffer");
        return body+offset;
    };
    for (auto& c : columns) {
        int64_t length,nulls; next_node(&length,&nulls);
        if (length!=rows || nulls<0 || nulls>length || (nulls && !c.nullable)) fail("field node does not match the batch");
        c.length=uint64_t(length); c.null_count=uint64_t(nulls);
        const auto* validity=next_buffer(nulls ? (c.length+7)/8 : 0); c.validity=nulls ? validity : nullptr;
        if (c.type.kind==Binary || c.type.kind==Utf8) {
            if (c.length+1>body_size/4) fail("offsets exceed the record batch body");
            c.offsets=reinterpret_cast<const int32_t*>(next_buffer(4*(c.length+1)));
            if (c.offsets[0]!=0) fail("offsets do not start at zero");
            for (uint64_t r=1;r<=c.length;++r) if (c.offsets[r]<c.offsets[r-1]) fail("decreasing offsets");
            c.value_bytes=uint64_t(c.offsets[c.length]); c.values=next_buffer(c.value_bytes);
        } else {
            if (c.type.kind==FixedList) {
                int64_t child,child_nulls; next_node(&child,&child_nulls);
                if (length>INT64_MAX/c.type.param || child!=length*c.type.param || child_nulls) fail("fixed-size list child does not match");
                next_buffer(0);
            }
            if (c.length>body_size/c.type.width()) fail("column exceeds the record batch body");
            c.value_bytes=c.length*c.type.width(); c.values=next_buffer(c.value_bytes);
        }
    }
    if (node!=node_count || buffer!=buffer_count) fail("unconsumed record batch nodes or buffers");
    return columns;
}
}
