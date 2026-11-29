// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "osm_pbf_format.hpp"
#include <rmm/device_uvector.hpp>
#include <rmm/device_buffer.hpp>
#include <cudf/column/column.hpp>
#include <vector>
namespace cugeo::geometry::cudf::detail::osm_pbf {
struct Counts { u64 nodes{}, ways{}, relations{}, tags{}, refs{}, members{}, strings{}; };
struct Block { Span bytes{}; Counts count{}, first{}; i64 granularity{100}, lat_offset{}, lon_offset{}; };
struct Tag { Span key{}, value{}; };
struct Entity {
  i64 id{}; double x{}, y{};
  u64 tags{}, tag_count{}, refs{}, ref_count{};
  u64 coord_first{}, coord_count{};
  bool significant{}, polygon_significant{}, area{}; unsigned suppressed{};
  Layer layer{Layer::other_relations};
  i64 inherited{-1};
};
struct Coord { double x{}, y{}; };
struct Member { i64 id{}, way{-1}; unsigned type{}, role{}; i64 next{-1}, ring{-1}; bool reverse{}, resolved{}; };
struct Ring { u64 first{}, count{}; i64 parent{-1}; double area{}; };
struct Feature { unsigned kind{}; u64 index{}; }; // Node, Way, Relation.
struct Data {
  rmm::device_buffer payload;
  rmm::device_uvector<Block> blocks;
  rmm::device_uvector<Span> strings;
  rmm::device_uvector<Tag> tags;
  rmm::device_uvector<Entity> nodes, ways, relations;
  rmm::device_uvector<i64> refs;
  rmm::device_uvector<Member> members;
  rmm::device_uvector<Coord> coords;
  rmm::device_uvector<Ring> rings;
  rmm::device_uvector<Feature> features;
  u64 rows{};
  Data(::cuda::stream_ref s, rmm::device_async_resource_ref r)
      : blocks(0,s,r), strings(0,s,r), tags(0,s,r), nodes(0,s,r), ways(0,s,r), relations(0,s,r),
        refs(0,s,r), members(0,s,r), coords(0,s,r), rings(0,s,r), features(0,s,r) {}
};
struct View {
  Entity* nodes; u64 nn; Entity* ways; u64 nw; Entity* relations; u64 nr;
  Tag const* tags; i64 const* refs; Member* members; Coord* coords; Ring* rings; Feature const* features;
};
inline View view(Data& d) { return {d.nodes.data(),d.nodes.size(),d.ways.data(),d.ways.size(),d.relations.data(),d.relations.size(),
  d.tags.data(),d.refs.data(),d.members.data(),d.coords.data(),d.rings.data(),d.features.data()}; }
void decode(Data&, rmm::device_buffer const& staged, Catalog const&, ::cuda::stream_ref, rmm::device_async_resource_ref);
void assemble(Data&, Layer, ::cuda::stream_ref, rmm::device_async_resource_ref);
std::vector<std::unique_ptr<::cudf::column>> columns(Data&, Layer, u64 first, u64 count,
    std::vector<unsigned> const& fields, ::cuda::stream_ref, rmm::device_async_resource_ref);
struct Wkb { rmm::device_buffer offsets, chars; };
Wkb wkb(Data&, Layer, u64 first, u64 count, ::cuda::stream_ref, rmm::device_async_resource_ref);
#ifdef __CUDACC__
__device__ inline bool ignored(Span k) {
  return equal(k,"created_by") || equal(k,"converted_by") || equal(k,"source") || equal(k,"time") || equal(k,"ele") ||
    equal(k,"note") || equal(k,"todo") || equal(k,"fixme") || equal(k,"FIXME") || starts(k,"openGeoDB:");
}
__device__ inline bool early_ignored(Span k) {
  return equal(k,"area") || equal(k,"created_by") || equal(k,"converted_by") || equal(k,"note") || equal(k,"todo") || equal(k,"fixme") || equal(k,"FIXME");
}
__device__ inline bool insignificant(Span k) {
  return equal(k,"created_by") || equal(k,"converted_by") || equal(k,"source") || equal(k,"time") || equal(k,"ele") || equal(k,"attribution");
}
__device__ inline Span tag(View d, Entity const& e, char const* key) {
  for (u64 j=0; j<e.tag_count; ++j) if (equal(d.tags[e.tags+j].key,key)) return d.tags[e.tags+j].value;
  return {};
}
__device__ inline Entity const& entity(View d, Feature f) { return f.kind==0?d.nodes[f.index]:f.kind==1?d.ways[f.index]:d.relations[f.index]; }
__device__ inline void fail(unsigned* error, unsigned code=1) { atomicCAS(error,0u,code); }
#endif
}
