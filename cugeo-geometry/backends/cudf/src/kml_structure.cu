// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "kml_columns.hpp"
#include "kml_markup.cuh"
#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <cub/device/device_partition.cuh>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/reverse_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/transform_scan.h>
#include <thrust/unique.h>
#include <cuda/functional>
#include <cuda/std/functional>
#include <utility>

namespace cugeo::geometry::cudf::detail::kml {
namespace {
template<class F> void each(std::uint64_t count, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource, F fn) {
  thrust::for_each_n(rmm::exec_policy_nosync(stream,resource),thrust::make_counting_iterator(std::uint64_t{}),count,fn);
  require_cuda(cudaGetLastError(),"KML structure pass");
}
// Copies count words from device in one transfer and raises CUGEO_GEOMETRY_CUDF_IO_ERROR unless words[0], the malformed-XML
// byte offset, is ~0.
void check(void const* device, std::uint64_t* words, std::size_t count, ::cuda::stream_ref stream) {
  require_cuda(cudaMemcpyAsync(words,device,count*sizeof(std::uint64_t),cudaMemcpyDeviceToHost,stream.get()),"KML structure status");
  require_cuda(cudaStreamSynchronize(stream.get()),"KML structure retire");
  if (words[0] != ~std::uint64_t{0}) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,"KML malformed XML at byte " + std::to_string(words[0]));
}
void check(rmm::device_uvector<unsigned long long> const& error, ::cuda::stream_ref stream) {
  static_assert(sizeof(unsigned long long)==sizeof(std::uint64_t));
  std::uint64_t failed{};
  check(error.data(),&failed,1,stream);
}
struct LessThan {
  std::uint8_t const* bytes;
  __device__ bool operator()(std::uint64_t at) const { return bytes[at]=='<'; }
};
struct Terminator {
  std::uint8_t const* bytes; std::uint64_t size;
  __device__ bool operator()(std::uint64_t at) const { return starts(bytes,at,size,"?>") || starts(bytes,at,size,"]]>"); }
};
struct Marks { std::uint64_t tags{}, terminators{}; };
struct CountMarks {
  std::uint8_t const* bytes; std::uint64_t size;
  __device__ Marks operator()(std::uint64_t at) const { return {LessThan{bytes}(at),Terminator{bytes,size}(at)}; }
};
struct AddMarks {
  __device__ Marks operator()(Marks a, Marks b) const { return {a.tags+b.tags,a.terminators+b.terminators}; }
};
constexpr std::uint64_t absent=~std::uint64_t{0};
// The first "?>" and "]]>" starts at or after a terminator index.
struct Following { std::uint64_t instruction{absent}, cdata{absent}; };
struct EndKind {
  std::uint8_t const* bytes; std::uint64_t const* terminators;
  __device__ Following operator()(std::uint64_t k) const {
    auto at=terminators[k]; return bytes[at]=='?' ? Following{at,absent} : Following{absent,at};
  }
};
struct Earliest {
  __device__ Following operator()(Following a, Following b) const {
    return {a.instruction<b.instruction ? a.instruction : b.instruction,a.cdata<b.cdata ? a.cdata : b.cdata};
  }
};
__device__ std::uint64_t lower(std::uint64_t const* positions, std::uint64_t count, std::uint64_t value) {
  std::uint64_t first{};
  while (first<count) { auto mid=first+(count-first)/2; if (positions[mid]<value) first=mid+1; else count=mid; }
  return first;
}
struct Tokenize {
  std::uint8_t const* bytes; std::uint64_t size; std::uint64_t const* positions; std::uint32_t count;
  std::uint64_t const* terminators; Following const* following; std::uint64_t terminator_count;
  Tag* tags; std::uint32_t* next; Work work;
  __device__ void operator()(std::uint64_t i) const {
    Tag tag; tag.begin=positions[i]; auto at=tag.begin+1;
    std::uint64_t inspected{};
    bool is_cdata=starts(bytes,at,size,"![CDATA[");
    if (starts(bytes,at,size,"!--")) {
      tag.kind=comment; at+=3;
      // Comment text excludes "--", so the first "--" closes the comment or makes it malformed.
      while (at<size && !starts(bytes,at,size,"--")) ++at;
      if (at+2<size && bytes[at+2]=='>') at+=3;
      else { tag.error=1; at=at+2<size ? at+2 : size; }
      inspected=at-tag.begin;
    } else if (is_cdata || (at<size && bytes[at]=='?')) {
      tag.kind=is_cdata ? cdata : instruction; at+=is_cdata ? 8 : 1;
      inspected=at-tag.begin;
      // The markup pass sorted every terminator start; the first of this kind at or after at closes it.
      auto first=lower(terminators,terminator_count,at);
      auto close=first==terminator_count ? absent : is_cdata ? following[first].cdata : following[first].instruction;
      if (close==absent) { tag.error=1; at=size; }
      else at=close+(is_cdata ? 3 : 2);
    } else {
      tag.kind=opening;
      if (at<size && bytes[at]=='/') { tag.kind=closing; ++at; }
      tag.name.begin=at;
      while (at<size && name_char(bytes[at])) ++at;
      tag.name.end=at; tag.attributes.begin=at;
      if (!valid_name(bytes,tag.name)) tag.error=1;
      // '<' is a lexical error anywhere in a tag, so the scan ends at the next candidate.
      unsigned quote{};
      while (at<size && bytes[at]!='<') {
        auto c=bytes[at];
        if (quote) { if (c==quote) quote=0; }
        else if (c=='\'' || c=='"') quote=c;
        else if (c=='>') break;
        ++at;
      }
      tag.attributes.end=at;
      if (at==size || bytes[at]=='<') tag.error=1;
      else {
        if (at>tag.name.end && bytes[at-1]=='/') {
          tag.attributes.end=at-1;
          if (tag.kind==closing) tag.error=1; else tag.kind=empty_tag;
        }
        ++at;
      }
      inspected=at-tag.begin+(tag.name.end-tag.name.begin);
      if (!tag.error && tag.kind==closing) {
        for (auto p=tag.attributes.begin;p<tag.attributes.end;++p) if (!whitespace(bytes[p])) tag.error=1;
        inspected+=tag.attributes.end-tag.attributes.begin;
      } else if (!tag.error) {
        Attributes attributes{bytes,tag.attributes}; while (attributes.next()) {}
        if (attributes.error) tag.error=1;
        inspected+=attributes.span.begin-tag.attributes.begin;
      }
    }
    tag.end=at; tags[i]=tag; next[i]=static_cast<std::uint32_t>(lower(positions,count,at)); work.add(inspected);
  }
};
struct Jump {
  std::uint32_t const* next; std::uint32_t const* origins; std::uint32_t count;
  std::uint32_t* jumped; std::uint32_t* propagated;
  __device__ void operator()(std::uint64_t i) const {
    auto destination=next[i]; jumped[i]=destination<count ? next[destination] : count;
    if (destination<count) atomicMin(propagated+destination,origins[i]);
  }
};
struct Delta {
  Tag const* tags; std::uint32_t const* origins;
  __device__ std::int64_t operator()(std::uint32_t i) const {
    return origins[i] ? 0 : tags[i].kind==opening ? 1 : tags[i].kind==closing ? -1 : 0;
  }
};
struct Validate {
  std::uint8_t const* bytes; std::uint64_t size; Tag const* tags; std::uint32_t const* next;
  std::uint32_t const* origins; std::int64_t const* depth; std::uint32_t count;
  unsigned long long* error;
  __device__ void operator()(std::uint64_t i) const {
    if (origins[i]) return;
    auto const& tag=tags[i]; auto after=depth[i]+Delta{tags,origins}(i);
    bool invalid=tag.error || depth[i]<0 || after<0 || (tag.kind==cdata && depth[i]==0);
    auto end=next[i]<count ? tags[next[i]].begin : size;
    if (next[i]==count && after!=0) invalid=true;
    for (auto at=tag.end;at<end;++at)
      if ((after==0 && !whitespace(bytes[at])) || starts(bytes,at,end,"]]>")) invalid=true;
    if (i==0) {
      auto at=starts(bytes,0,size,"\xef\xbb\xbf") ? 3ull : 0ull;
      for (;at<tag.begin;++at) if (!whitespace(bytes[at])) invalid=true;
    }
    if (invalid) atomicMin(error,static_cast<unsigned long long>(tag.begin));
  }
};
struct SelectTag {
  Tag const* tags; std::uint32_t const* origins; bool close;
  __device__ bool operator()(std::uint32_t i) const {
    return origins[i]==0 && (close ? tags[i].kind==closing : tags[i].kind==opening || tags[i].kind==empty_tag);
  }
};
struct Scope {
  std::int64_t depth; std::uint64_t position, index;
};
struct ScopeLess {
  __host__ __device__ bool operator()(Scope const& a, Scope const& b) const {
    return a.depth<b.depth || (a.depth==b.depth && a.position<b.position);
  }
};
struct ParentScope {
  Tag const* tags; std::int64_t const* depths; std::uint32_t const* openings;
  __device__ Scope operator()(std::uint32_t i) const { auto at=openings[i]; return {depths[at],tags[at].begin,i}; }
};
struct CloseScope {
  Tag const* tags; std::int64_t const* depths;
  __device__ Scope operator()(std::uint32_t i) const { return {depths[i]-1,tags[i].begin,i}; }
};
struct Position {
  Tag const* tags;
  __device__ std::uint64_t operator()(std::uint32_t i) const { return tags[i].begin; }
};
__device__ std::uint32_t lower(Scope const* values, std::uint32_t count, Scope value) {
  std::uint32_t first{};
  while (first<count) { auto mid=first+(count-first)/2; if (ScopeLess{}(values[mid],value)) first=mid+1; else count=mid; }
  return first;
}
struct MakeNodes {
  std::uint8_t const* bytes; Tag const* tokens; std::uint32_t const* openings;
  std::uint64_t const* opening_positions; Scope const* parents; Scope const* closings;
  std::int64_t const* depth; std::uint32_t count,close_count;
  Node* nodes; Tag* tags; unsigned long long* error;
  __device__ void operator()(std::uint64_t i) const {
    auto source=openings[i]; auto tag=tokens[source]; auto level=depth[source];
    Node node; node.text={tag.end,tag.end}; node.next=i+1; node.layer=~std::uint32_t{0};
    bool invalid=level<0 || (level==0 && i!=0);
    if (level>0) {
      auto parent=lower(parents,count,{level-1,tag.begin,0});
      if (!parent || parents[parent-1].depth!=level-1) invalid=true;
      else node.parent=parents[parent-1].index;
    }
    if (tag.kind==opening) {
      auto end=lower(closings,close_count,{level,tag.begin,0});
      if (end==close_count || closings[end].depth!=level) invalid=true;
      else {
        auto const& close=tokens[closings[end].index];
        if (!same(bytes,tag.name,close.name)) invalid=true;
        node.text.end=close.begin; node.next=static_cast<std::uint32_t>(lower(opening_positions,count,close.end));
      }
    }
    if (invalid) atomicMin(error,static_cast<unsigned long long>(tag.begin));
    nodes[i]=node; tags[i]=tag;
  }
};
__device__ Element element(std::uint8_t const* bytes, Span local) {
  struct Entry { char const* name; Element value; };
  Entry const names[]={{"Document",Element::document},{"Folder",Element::folder},{"Placemark",Element::placemark},
    {"name",Element::name},{"description",Element::description},{"Schema",Element::schema},
    {"SimpleField",Element::simple_field},{"ExtendedData",Element::extended_data},{"Data",Element::data},
    {"value",Element::value},{"SchemaData",Element::schema_data},{"SimpleData",Element::simple_data},
    {"Point",Element::point},{"LineString",Element::line},{"Polygon",Element::polygon},
    {"MultiGeometry",Element::multi},{"outerBoundaryIs",Element::outer},{"innerBoundaryIs",Element::inner},
    {"LinearRing",Element::ring},{"coordinates",Element::coordinates},{"Model",Element::unsupported}};
  for (auto entry:names) if (literal(bytes,local,entry.name)) return entry.value;
  return Element::other;
}
// The attribute that holds a metadata key's text when the tag's local name is Data, SimpleData or
// SchemaData, whatever its namespace; null otherwise. Every key node has one of these names.
__device__ char const* key_attribute(std::uint8_t const* bytes, Span name) {
  auto separator=colon(bytes,name);
  auto local=Span{separator==name.end ? name.begin : separator+1,name.end};
  if (literal(bytes,local,"Data") || literal(bytes,local,"SimpleData")) return "name";
  return literal(bytes,local,"SchemaData") ? "schemaUrl" : nullptr;
}
struct CountAttributes {
  std::uint8_t const* bytes; Tag const* tags; std::uint64_t* bindings; std::uint64_t* grouped; std::uint64_t* texts;
  __device__ void operator()(std::uint64_t i) const {
    std::uint64_t declared{}, listed{}, text{};
    auto key=key_attribute(bytes,tags[i].name);
    Attributes list{bytes,tags[i].attributes};
    while (list.next()) {
      ++listed;
      if (binding(bytes,list.name)) ++declared;
      if (binding(bytes,list.name) || (key && literal(bytes,list.name,key))) text+=list.value.end-list.value.begin;
    }
    bindings[i]=declared; grouped[i]=listed>1 ? listed : 0; texts[i]=text;
  }
};
// Writes each declaration and its URI decoded once into text at the start of the node's text; a
// decoded value is never longer than its source.
struct DeclareBindings {
  std::uint8_t const* bytes; Tag const* tags; Node const* nodes; std::uint64_t const* offsets;
  std::uint64_t const* texts; Binding* out; std::uint8_t* text; Work work;
  __device__ void operator()(std::uint64_t i) const {
    auto at=offsets[i]; auto written=texts[i];
    Attributes list{bytes,tags[i].attributes};
    while (list.next()) if (binding(bytes,list.name)) {
      Binding declared; declared.prefix=bound_prefix(list.name);
      declared.node=static_cast<std::uint32_t>(i); declared.end=nodes[i].next;
      declared.kind=bound(bytes,declared.prefix,list.value).kind;
      TextReader value{bytes,list.value.begin,list.value.end}; value.attribute=true;
      declared.text.begin=written;
      for (int c; (c=value.get())!=-1;) text[written++]=static_cast<std::uint8_t>(c);
      declared.text.end=written;
      written=declared.text.begin+(list.value.end-list.value.begin);
      work.add(list.value.end-list.value.begin);
      out[at++]=declared;
    }
  }
};
struct PrefixOrder {
  std::uint8_t const* bytes;
  __device__ bool operator()(Binding const& a, Binding const& b) const {
    auto compared=compare(bytes,a.prefix,b.prefix);
    return compared<0 || (compared==0 && a.node<b.node);
  }
};
// Orders declarations, as indices into the declarations, by kind and decoded URI.
struct SpaceOrder {
  std::uint8_t const* text; Binding const* bindings; Work work;
  __device__ int order(std::uint32_t a, std::uint32_t b) const {
    auto const& x=bindings[a]; auto const& y=bindings[b];
    if (x.kind!=y.kind) return x.kind<y.kind ? -1 : 1;
    std::uint64_t steps{};
    auto compared=compare(text,x.text,y.text,steps);
    work.add(steps);
    return compared;
  }
  __device__ bool operator()(std::uint32_t a, std::uint32_t b) const { return order(a,b)<0; }
};
// 1 where a sorted run of indices equal under Order starts.
template <class Order> struct RunStart {
  Order order; std::uint32_t const* sorted;
  __device__ std::uint32_t operator()(std::uint32_t i) const { return i==0 || order.order(sorted[i-1],sorted[i])!=0; }
};
struct AssignSpace {
  Binding* bindings; std::uint32_t const* sorted; std::uint32_t const* spaces;
  __device__ void operator()(std::uint64_t i) const { bindings[sorted[i]].space=spaces[i]+1; }
};
struct GroupStart {
  std::uint8_t const* bytes; Binding const* bindings;
  __device__ std::uint32_t operator()(std::uint32_t i) const {
    return i && compare(bytes,bindings[i-1].prefix,bindings[i].prefix)==0 ? 0 : i;
  }
};
struct ScopeEnd {
  Binding* bindings; std::uint32_t const* groups; std::uint64_t* ends;
  __device__ void operator()(std::uint64_t i) const {
    bindings[i].group=groups[i]; ends[i]=(std::uint64_t{groups[i]}<<32)|bindings[i].end;
  }
};
struct BindingLevel {
  Binding* bindings; std::uint64_t const* ends; std::uint32_t count; Binding* levels;
  __device__ void operator()(std::uint64_t i) const {
    auto group=bindings[i].group; auto key=(std::uint64_t{group}<<32)|bindings[i].node;
    std::uint32_t first=group,last=count;
    while (first<last) { auto mid=first+(last-first)/2; if (ends[mid]<=key) first=mid+1; else last=mid; }
    bindings[i].level=static_cast<std::uint32_t>(i-group+1)-(first-group);
    levels[i]=bindings[i];
  }
};
struct LevelOrder {
  __device__ bool operator()(Binding const& a, Binding const& b) const {
    if (a.group!=b.group) return a.group<b.group;
    return a.level<b.level || (a.level==b.level && a.node<b.node);
  }
};
__device__ Span prefix_of(std::uint8_t const* bytes, Span name, std::uint64_t separator) {
  return {name.begin,separator==name.end ? name.begin : separator};
}
struct RootNamespace {
  std::uint8_t const* bytes; Tag const* tags; Bindings bindings; Namespace* root;
  __device__ void operator()(std::uint64_t) const {
    std::uint64_t steps{}; auto name=tags[0].name;
    *root=bindings.resolve(0,prefix_of(bytes,name,colon(bytes,name)),steps).kind;
  }
};
struct Classify {
  std::uint8_t const* bytes; Tag const* tags; Node* nodes; Bindings bindings; Namespace const* root;
  std::uint64_t const* grouped; Attribute* attributes; unsigned long long* error; Work work;
  __device__ void operator()(std::uint64_t i) const {
    std::uint64_t steps{};
    auto name=tags[i].name; auto separator=colon(bytes,name);
    auto uri=bindings.resolve(static_cast<std::uint32_t>(i),prefix_of(bytes,name,separator),steps);
    bool kml=uri.kind==Namespace::kml || (uri.kind==Namespace::absent && *root==Namespace::absent);
    auto local=Span{separator==name.end ? name.begin : separator+1,name.end};
    bool invalid=uri.kind==Namespace::unbound || (i==0 && (!kml || !literal(bytes,local,"kml")));
    nodes[i].element=kml ? element(bytes,local) : uri.kind==Namespace::gx &&
      (literal(bytes,local,"Track") || literal(bytes,local,"MultiTrack")) ? Element::unsupported : Element::other;
    nodes[i].id=attribute(bytes,tags[i],"id");
    auto at=grouped[i]; bool group=grouped[i+1]>at;
    Attributes a{bytes,tags[i].attributes};
    while (a.next()) {
      auto split=colon(bytes,a.name);
      Attribute record; record.node=static_cast<std::uint32_t>(i);
      record.name={split==a.name.end ? a.name.begin : split+1,a.name.end};
      if (binding(bytes,a.name)) {
        record.name=a.name; record.space=binding_space;
        TextReader value{bytes,a.value.begin,a.value.end}; value.attribute=true;
        while (value.get()!=-1) {}
        invalid|=value.error;
      } else if (split!=a.name.end) {
        auto resolved=bindings.resolve(static_cast<std::uint32_t>(i),{a.name.begin,split},steps);
        invalid|=resolved.kind==Namespace::unbound;
        record.space=resolved.space;
      }
      if (group) attributes[at++]=record;
    }
    work.add(steps+(a.span.begin-tags[i].attributes.begin));
    if (invalid) atomicMin(error,static_cast<unsigned long long>(tags[i].begin));
  }
};
// Attributes sorted by AttributeOrder hold a duplicate exactly where neighbours compare equal.
struct DuplicateAttributes {
  std::uint8_t const* bytes; Attribute const* attributes; Tag const* tags; unsigned long long* error; Work work;
  __device__ void operator()(std::uint64_t i) const {
    if (AttributeOrder{bytes,work}.order(attributes[i],attributes[i+1])==0)
      atomicMin(error,static_cast<unsigned long long>(tags[attributes[i].node].begin));
  }
};
struct Uncontained {
  Node const* nodes;
  __device__ std::uint32_t operator()(std::uint32_t u) const {
    auto e=nodes[u].element; return u && e!=Element::document && e!=Element::folder ? nodes[u].next : 0;
  }
};
// cover[v] is the largest subtree end of a node at or before v that is neither Document nor Folder,
// the root aside. Such a node u with u <= v < end(u) is an ancestor-or-self of v.
struct MarkContainers {
  Node* nodes; std::uint32_t const* cover; Work work;
  __device__ void operator()(std::uint64_t v) const { nodes[v].container=cover[v]<=v; work.add(1); }
};
struct ContainerFacts {
  Node const* nodes; std::uint32_t* names; std::uint32_t* features;
  __device__ void operator()(std::uint64_t i) const {
    auto parent=nodes[i].parent;
    if (i && nodes[parent].container) {
      if (nodes[i].element==Element::name) atomicMin(names+parent,static_cast<std::uint32_t>(i));
      if (nodes[i].element==Element::placemark) atomicExch(features+parent,1u);
    }
  }
};
struct MetadataKind {
  std::uint8_t const* bytes; Tag const* tags; Node const* nodes; unsigned kind;
  __device__ bool operator()(std::uint32_t i) const {
    if (kind==0) return nodes[i].container;
    if (kind==1) return nodes[i].element==Element::simple_field && nodes[nodes[i].parent].element==Element::schema &&
      nodes[nodes[nodes[i].parent].parent].container;
    Key key; return field_key(bytes,tags,nodes,i,key);
  }
};
struct ContainerMetadata {
  Node const* nodes; std::uint32_t const* names; std::uint32_t const* features;
  __device__ Container operator()(std::uint32_t i) const {
    return {i,nodes[i].element,names[i]==~std::uint32_t{0} ? Span{} : nodes[names[i]].text,features[i]!=0};
  }
};
// A SimpleField with its Schema's id, which Classify found once per node.
struct SchemaMetadata {
  std::uint8_t const* bytes; Tag const* tags; Node const* nodes; Work work;
  __device__ SchemaField operator()(std::uint32_t i) const {
    std::uint64_t steps{};
    SchemaField field{nodes[nodes[i].parent].id};
    field.name=attribute(bytes,tags[i],"name",steps); field.type=attribute(bytes,tags[i],"type",steps);
    work.add(steps);
    return field;
  }
};
struct KeyMetadata {
  std::uint8_t const* bytes; Tag const* tags; Node const* nodes;
  __device__ Key operator()(std::uint32_t i) const { Key key; (void)field_key(bytes,tags,nodes,i,key); return key; }
};
// Decoded key text: a Data or SimpleData name and a SchemaData schema URL. space numbers the decoded
// schema URL, shared by a SimpleData key with its SchemaData; equal for equal URLs.
struct KeyText { Span name{}, schema{}; std::uint32_t space{}; };
// Decodes each key's own name or schema URL once into text after its node's declared URIs, and maps
// the node to its key.
struct DecodeKeys {
  std::uint8_t const* bytes; Tag const* tags; Key const* keys; std::uint64_t const* offsets;
  std::uint8_t* text; KeyText* decoded; std::uint32_t* key_of; unsigned long long* error; Work work;
  __device__ void operator()(std::uint64_t i) const {
    auto const& key=keys[i]; auto at=offsets[key.node];
    Attributes list{bytes,tags[key.node].attributes};
    while (list.next()) if (binding(bytes,list.name)) at+=list.value.end-list.value.begin;
    auto source=key.element==Element::schema_data ? key.schema : key.name;
    TextReader value{bytes,source.begin,source.end}; value.attribute=true;
    Span written{at,at};
    for (int c; (c=value.get())!=-1;) text[written.end++]=static_cast<std::uint8_t>(c);
    if (value.error) atomicMin(error,static_cast<unsigned long long>(tags[key.node].begin));
    KeyText out; (key.element==Element::schema_data ? out.schema : out.name)=written;
    decoded[i]=out; key_of[key.node]=static_cast<std::uint32_t>(i);
    work.add(source.end-source.begin);
  }
};
struct ShareSchema {
  Node const* nodes; std::uint32_t const* key_of; Key* keys; KeyText* decoded;
  __device__ void operator()(std::uint64_t i) const {
    if (keys[i].element!=Element::simple_data) return;
    auto parent=key_of[nodes[keys[i].node].parent];
    keys[i].schema=keys[parent].schema; decoded[i].space=decoded[parent].space;
  }
};
// Orders keys, as indices, by their own decoded schema URL.
struct SchemaOrder {
  std::uint8_t const* text; KeyText const* decoded; Work work;
  __device__ int order(std::uint32_t a, std::uint32_t b) const {
    std::uint64_t steps{};
    auto compared=compare(text,decoded[a].schema,decoded[b].schema,steps);
    work.add(steps);
    return compared;
  }
  __device__ bool operator()(std::uint32_t a, std::uint32_t b) const { return order(a,b)<0; }
};
struct AssignSchemaSpace {
  KeyText* decoded; std::uint32_t const* sorted; std::uint32_t const* runs;
  __device__ void operator()(std::uint64_t i) const { decoded[sorted[i]].space=runs[i]; }
};
// Orders keys, as indices, by container, element, schema URL number and decoded name.
struct KeyOrder {
  std::uint8_t const* text; Key const* keys; KeyText const* decoded; Work work;
  __device__ int order(std::uint32_t a, std::uint32_t b) const {
    auto const& x=keys[a]; auto const& y=keys[b];
    if (x.container!=y.container) return x.container<y.container ? -1 : 1;
    if (x.element!=y.element) return x.element<y.element ? -1 : 1;
    if (decoded[a].space!=decoded[b].space) return decoded[a].space<decoded[b].space ? -1 : 1;
    std::uint64_t steps{};
    auto compared=compare(text,decoded[a].name,decoded[b].name,steps);
    work.add(steps);
    return compared;
  }
  __device__ bool operator()(std::uint32_t a, std::uint32_t b) const { return order(a,b)<0; }
};
// Keeps the first key of each run of equal keys and maps every key's node to its run.
struct DistinctKeys {
  Key const* keys; std::uint32_t const* sorted; std::uint32_t const* runs; Key* distinct; std::uint32_t* key_of;
  __device__ void operator()(std::uint64_t i) const {
    auto const& key=keys[sorted[i]]; auto run=runs[i]-1;
    if (i==0 || runs[i-1]!=runs[i]) distinct[run]=key;
    key_of[key.node]=run;
  }
};
struct LayerBinding { std::uint32_t node,layer; };
struct BindLayer {
  LayerBinding const* bindings; std::uint32_t* layers;
  __device__ void operator()(std::uint64_t i) const { auto binding=bindings[i]; layers[binding.node]=binding.layer; }
};
struct Apply {
  Node* nodes; std::uint32_t const* layers; std::uint32_t const* key_of; std::uint32_t const* fields;
  __device__ void operator()(std::uint64_t i) const {
    auto parent=nodes[i].parent;
    if (nodes[i].element==Element::placemark && nodes[parent].container) nodes[i].layer=layers[parent];
    if (nodes[parent].element==Element::placemark) {
      if (nodes[i].element==Element::name) nodes[i].field=1;
      if (nodes[i].element==Element::description) nodes[i].field=2;
    }
    auto key_node=nodes[i].element==Element::value ? parent : static_cast<std::uint32_t>(i);
    auto key=key_of[key_node];
    if (key!=~std::uint32_t{0} && (key_node==i || nodes[parent].element==Element::data)) nodes[i].field=fields[key];
  }
};
struct Totals {
  unsigned long long const* error; std::uint64_t const* declared; std::uint64_t const* grouped; std::uint64_t const* texts;
  std::uint32_t count; std::uint64_t* words;
  __device__ void operator()(std::uint64_t) const {
    words[0]=*error; words[1]=declared[count]; words[2]=grouped[count]; words[3]=texts[count];
  }
};
struct Tokens { rmm::device_uvector<Tag> tags; rmm::device_uvector<std::uint32_t> next; };
// The tag of each counted '<' and its lexical successor. Terminator lists and partition storage are released on
// stream before return.
Tokens tokenize(std::uint8_t const* bytes,std::uint64_t size,Marks marks,::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource) {
  auto count=static_cast<std::uint32_t>(marks.tags);
  auto sequence=thrust::make_counting_iterator(std::uint64_t{});
  rmm::device_uvector<std::uint64_t> positions(count,stream,resource),terminators(marks.terminators,stream,resource);
  rmm::device_uvector<std::int64_t> partitioned(2,stream,resource);
  std::size_t scratch_bytes{};
  auto partition=[&](void* scratch) {
    return cub::DevicePartition::If(scratch,scratch_bytes,sequence,positions.begin(),terminators.begin(),
      thrust::make_discard_iterator(),partitioned.data(),static_cast<std::int64_t>(size),LessThan{bytes},
      Terminator{bytes,size},stream.get());
  };
  require_cuda(partition(nullptr),"KML markup partition workspace");
  rmm::device_buffer scratch{scratch_bytes,stream,resource};
  require_cuda(partition(scratch.data()),"KML markup partition");
  rmm::device_uvector<Following> following(marks.terminators,stream,resource);
  auto kinds=thrust::make_transform_iterator(sequence,EndKind{bytes,terminators.data()});
  thrust::inclusive_scan(rmm::exec_policy_nosync(stream,resource),thrust::make_reverse_iterator(kinds+marks.terminators),
    thrust::make_reverse_iterator(kinds),thrust::make_reverse_iterator(following.end()),Earliest{});
  Tokens out{rmm::device_uvector<Tag>(count,stream,resource),rmm::device_uvector<std::uint32_t>(count,stream,resource)};
  each(count,stream,resource,Tokenize{bytes,size,positions.data(),count,terminators.data(),following.data(),marks.terminators,
    out.tags.data(),out.next.data(),Work{work_meter}});
  return out;
}
// Each node's text, as offsets with the total in the last entry: its declared URIs decoded, then room for
// its name and schemaUrl values.
struct NodeText { rmm::device_uvector<std::uint64_t> offsets; rmm::device_uvector<std::uint8_t> text; };
// Resolves every node's namespace and element and raises malformed XML, including duplicate attributes.
// Declaration and attribute records are released on stream before return.
NodeText resolve_namespaces(std::uint8_t const* bytes,Tag const* tags,Node* nodes,std::uint32_t open_count,
    rmm::device_uvector<unsigned long long>& error,::cuda::stream_ref stream,rmm::device_async_resource_ref resource) {
  auto indices=thrust::make_counting_iterator(std::uint32_t{});
  // Per node, its namespace declarations, the attributes that duplicate detection groups and the
  // source bytes of its declared URIs and its metadata key value, as offsets with the totals
  // in the last entry.
  rmm::device_uvector<std::uint64_t> declared(open_count+1,stream,resource),grouped(open_count+1,stream,resource),
    texts(open_count+1,stream,resource);
  each(open_count,stream,resource,CountAttributes{bytes,tags,declared.data(),grouped.data(),texts.data()});
  for (auto offsets : {&declared,&grouped,&texts}) {
    require_cuda(cudaMemsetAsync(offsets->data()+open_count,0,sizeof(std::uint64_t),stream.get()),"KML attribute count clear");
    thrust::exclusive_scan(rmm::exec_policy_nosync(stream,resource),offsets->begin(),offsets->end(),offsets->begin());
  }
  rmm::device_uvector<std::uint64_t> status(4,stream,resource);
  each(1,stream,resource,Totals{error.data(),declared.data(),grouped.data(),texts.data(),open_count,status.data()});
  std::uint64_t words[4]{};
  check(status.data(),words,4,stream);
  auto binding_total=words[1],attribute_total=words[2],text_total=words[3];
  if (binding_total>=std::uint64_t{0xffffffff}) throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,"KML namespace declarations exceed address space");
  auto binding_count=static_cast<std::uint32_t>(binding_total);
  rmm::device_uvector<Binding> by_node(binding_count,stream,resource),by_level(binding_count,stream,resource);
  rmm::device_uvector<std::uint64_t> scope_ends(binding_count,stream,resource);
  rmm::device_uvector<std::uint32_t> groups(binding_count,stream,resource);
  rmm::device_uvector<std::uint8_t> text(text_total,stream,resource);
  each(open_count,stream,resource,DeclareBindings{bytes,tags,nodes,declared.data(),texts.data(),by_node.data(),
    text.data(),Work{work_meter}});
  thrust::sort(rmm::exec_policy_nosync(stream,resource),by_node.begin(),by_node.end(),PrefixOrder{bytes});
  rmm::device_uvector<std::uint32_t> by_space(binding_count,stream,resource),spaces(binding_count,stream,resource);
  thrust::copy_n(rmm::exec_policy_nosync(stream,resource),indices,binding_count,by_space.begin());
  SpaceOrder space_order{text.data(),by_node.data(),Work{work_meter}};
  thrust::sort(rmm::exec_policy_nosync(stream,resource),by_space.begin(),by_space.end(),space_order);
  thrust::transform_inclusive_scan(rmm::exec_policy_nosync(stream,resource),indices,indices+binding_count,spaces.begin(),
    RunStart<SpaceOrder>{space_order,by_space.data()},::cuda::std::plus<>{});
  each(binding_count,stream,resource,AssignSpace{by_node.data(),by_space.data(),spaces.data()});
  thrust::transform_inclusive_scan(rmm::exec_policy_nosync(stream,resource),indices,indices+binding_count,groups.begin(),
    GroupStart{bytes,by_node.data()},::cuda::maximum<>{});
  each(binding_count,stream,resource,ScopeEnd{by_node.data(),groups.data(),scope_ends.data()});
  thrust::sort(rmm::exec_policy_nosync(stream,resource),scope_ends.begin(),scope_ends.end());
  each(binding_count,stream,resource,BindingLevel{by_node.data(),scope_ends.data(),binding_count,by_level.data()});
  thrust::sort(rmm::exec_policy_nosync(stream,resource),by_level.begin(),by_level.end(),LevelOrder{});
  Bindings scope{bytes,by_node.data(),scope_ends.data(),by_level.data(),binding_count};
  rmm::device_uvector<Namespace> root(1,stream,resource);
  each(1,stream,resource,RootNamespace{bytes,tags,scope,root.data()});
  rmm::device_uvector<Attribute> attributes(attribute_total,stream,resource);
  each(open_count,stream,resource,Classify{bytes,tags,nodes,scope,root.data(),grouped.data(),attributes.data(),
    error.data(),Work{work_meter}});
  thrust::sort(rmm::exec_policy_nosync(stream,resource),attributes.begin(),attributes.end(),
    AttributeOrder{bytes,Work{work_meter}});
  if (attribute_total>1) each(attribute_total-1,stream,resource,DuplicateAttributes{bytes,attributes.data(),tags,error.data(),
    Work{work_meter}});
  check(error,stream);
  return {std::move(texts),std::move(text)};
}
// The distinct metadata keys in KeyOrder and each node's index among them, ~0 for a node that is not a key, from
// the keys at the selected nodes. Each key's name or schema URL is decoded once into the nodes' text and schema URLs
// are numbered by their decoded text; key records, decoded text and sort storage are released on stream before
// return.
struct KeySet { rmm::device_uvector<Key> distinct; rmm::device_uvector<std::uint32_t> key_of; };
KeySet distinct_keys(std::uint8_t const* bytes,Tag const* tags,Node const* nodes,std::uint32_t open_count,
    std::uint32_t const* selected,std::uint32_t key_count,NodeText node_text,
    rmm::device_uvector<unsigned long long>& error,::cuda::stream_ref stream,rmm::device_async_resource_ref resource) {
  auto indices=thrust::make_counting_iterator(std::uint32_t{});
  rmm::device_uvector<Key> keys(key_count,stream,resource);
  thrust::transform(rmm::exec_policy_nosync(stream,resource),selected,selected+key_count,keys.begin(),
    KeyMetadata{bytes,tags,nodes});
  rmm::device_uvector<KeyText> decoded(key_count,stream,resource);
  rmm::device_uvector<std::uint32_t> by_key(key_count,stream,resource),runs(key_count,stream,resource);
  KeySet out{rmm::device_uvector<Key>(key_count,stream,resource),rmm::device_uvector<std::uint32_t>(open_count,stream,resource)};
  thrust::fill(rmm::exec_policy_nosync(stream,resource),out.key_of.begin(),out.key_of.end(),~std::uint32_t{0});
  auto text=node_text.text.data();
  each(key_count,stream,resource,DecodeKeys{bytes,tags,keys.data(),node_text.offsets.data(),text,decoded.data(),
    out.key_of.data(),error.data(),Work{work_meter}});
  check(error,stream);
  thrust::copy_n(rmm::exec_policy_nosync(stream,resource),indices,key_count,by_key.begin());
  SchemaOrder schema_order{text,decoded.data(),Work{work_meter}};
  thrust::sort(rmm::exec_policy_nosync(stream,resource),by_key.begin(),by_key.end(),schema_order);
  thrust::transform_inclusive_scan(rmm::exec_policy_nosync(stream,resource),indices,indices+key_count,runs.begin(),
    RunStart<SchemaOrder>{schema_order,by_key.data()},::cuda::std::plus<>{});
  each(key_count,stream,resource,AssignSchemaSpace{decoded.data(),by_key.data(),runs.data()});
  each(key_count,stream,resource,ShareSchema{nodes,out.key_of.data(),keys.data(),decoded.data()});
  thrust::copy_n(rmm::exec_policy_nosync(stream,resource),indices,key_count,by_key.begin());
  KeyOrder key_order{text,keys.data(),decoded.data(),Work{work_meter}};
  thrust::stable_sort(rmm::exec_policy_nosync(stream,resource),by_key.begin(),by_key.end(),key_order);
  thrust::transform_inclusive_scan(rmm::exec_policy_nosync(stream,resource),indices,indices+key_count,runs.begin(),
    RunStart<KeyOrder>{key_order,by_key.data()},::cuda::std::plus<>{});
  each(key_count,stream,resource,DistinctKeys{keys.data(),by_key.data(),runs.data(),out.distinct.data(),out.key_of.data()});
  if (key_count) {
    std::uint32_t distinct_count{};
    require_cuda(cudaMemcpyAsync(&distinct_count,runs.data()+key_count-1,sizeof(distinct_count),cudaMemcpyDeviceToHost,
      stream.get()),"KML distinct key count");
    require_cuda(cudaStreamSynchronize(stream.get()),"KML distinct key count retire");
    out.distinct.resize(distinct_count,stream);
  }
  return out;
}
}

Planned plan(int descriptor,std::string const& path,std::uint8_t const* bytes,std::uint64_t size,
             ::cuda::stream_ref stream,rmm::device_async_resource_ref resource) {
  validate_xml(bytes,size,stream,resource);
  auto sequence=thrust::make_counting_iterator(std::uint64_t{});
  auto marks=thrust::transform_reduce(rmm::exec_policy(stream,resource),sequence,sequence+size,CountMarks{bytes,size},Marks{},AddMarks{});
  if (!marks.tags) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,"KML document has no markup");
  if (marks.tags>=std::uint64_t{0xffffffff}) throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,"KML markup exceeds node address space");
  auto count=static_cast<std::uint32_t>(marks.tags);
  auto tokenized=tokenize(bytes,size,marks,stream,resource);
  auto& tokens=tokenized.tags; auto& next=tokenized.next;
  rmm::device_uvector<std::uint32_t> jumped(count,stream,resource),origins(count,stream,resource),propagated(count,stream,resource);
  auto indices=thrust::make_counting_iterator(std::uint32_t{});
  thrust::copy_n(rmm::exec_policy_nosync(stream,resource),indices,count,origins.begin());
  // After doubling k times, origins includes every predecessor within 2^k
  // successor steps. Only candidates on the lexical chain from zero get zero;
  // markup-looking bytes inside comments, CDATA and quoted tags stay excluded.
  auto lexical_next=rmm::device_uvector<std::uint32_t>(count,stream,resource);
  thrust::copy(rmm::exec_policy_nosync(stream,resource),next.begin(),next.end(),lexical_next.begin());
  for (std::uint64_t reach=1;reach<count;reach*=2) {
    thrust::copy(rmm::exec_policy_nosync(stream,resource),origins.begin(),origins.end(),propagated.begin());
    each(count,stream,resource,Jump{next.data(),origins.data(),count,jumped.data(),propagated.data()});
    std::swap(next,jumped); std::swap(origins,propagated);
  }
  rmm::device_uvector<std::int64_t> depth(count,stream,resource),deltas(count,stream,resource);
  thrust::transform(rmm::exec_policy_nosync(stream,resource),indices,indices+count,deltas.begin(),Delta{tokens.data(),origins.data()});
  thrust::exclusive_scan(rmm::exec_policy_nosync(stream,resource),deltas.begin(),deltas.end(),depth.begin());
  rmm::device_uvector<unsigned long long> error(1,stream,resource);
  require_cuda(cudaMemsetAsync(error.data(),255,sizeof(unsigned long long),stream.get()),"KML structure clear");
  each(count,stream,resource,Validate{bytes,size,tokens.data(),lexical_next.data(),origins.data(),depth.data(),count,error.data()});
  check(error,stream);
  auto open_count=thrust::count_if(rmm::exec_policy(stream,resource),indices,indices+count,SelectTag{tokens.data(),origins.data(),false});
  auto close_count=thrust::count_if(rmm::exec_policy(stream,resource),indices,indices+count,SelectTag{tokens.data(),origins.data(),true});
  if (!open_count) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,"KML document has no root");
  rmm::device_uvector<std::uint32_t> openings(open_count,stream,resource),closings(close_count,stream,resource);
  thrust::copy_if(rmm::exec_policy_nosync(stream,resource),indices,indices+count,openings.begin(),SelectTag{tokens.data(),origins.data(),false});
  thrust::copy_if(rmm::exec_policy_nosync(stream,resource),indices,indices+count,closings.begin(),SelectTag{tokens.data(),origins.data(),true});
  rmm::device_uvector<Scope> parents(open_count,stream,resource),ends(close_count,stream,resource);
  rmm::device_uvector<std::uint64_t> opening_positions(open_count,stream,resource);
  auto token=tokens.data(); auto depths=depth.data(); auto open=openings.data();
  thrust::transform(rmm::exec_policy_nosync(stream,resource),indices,indices+open_count,parents.begin(),
    ParentScope{token,depths,open});
  thrust::transform(rmm::exec_policy_nosync(stream,resource),openings.begin(),openings.end(),opening_positions.begin(),
    Position{token});
  thrust::transform(rmm::exec_policy_nosync(stream,resource),closings.begin(),closings.end(),ends.begin(),
    CloseScope{token,depths});
  thrust::sort(rmm::exec_policy_nosync(stream,resource),parents.begin(),parents.end(),ScopeLess{});
  thrust::sort(rmm::exec_policy_nosync(stream,resource),ends.begin(),ends.end(),ScopeLess{});
  Planned out; out.node_count=open_count;
  out.nodes=rmm::device_buffer{open_count*sizeof(Node),stream,resource};
  rmm::device_uvector<Tag> tags(open_count,stream,resource);
  auto nodes=static_cast<Node*>(out.nodes.data());
  each(open_count,stream,resource,MakeNodes{bytes,token,open,opening_positions.data(),parents.data(),ends.data(),depths,
    static_cast<std::uint32_t>(open_count),static_cast<std::uint32_t>(close_count),nodes,tags.data(),error.data()});
  auto node_text=resolve_namespaces(bytes,tags.data(),nodes,static_cast<std::uint32_t>(open_count),error,stream,resource);
  rmm::device_uvector<std::uint32_t> cover(open_count,stream,resource);
  thrust::transform_inclusive_scan(rmm::exec_policy_nosync(stream,resource),indices,indices+open_count,cover.begin(),
    Uncontained{nodes},::cuda::maximum<>{});
  each(open_count,stream,resource,MarkContainers{nodes,cover.data(),Work{work_meter}});
  rmm::device_uvector<std::uint32_t> names(open_count,stream,resource),features(open_count,stream,resource);
  thrust::fill(rmm::exec_policy_nosync(stream,resource),names.begin(),names.end(),~std::uint32_t{0});
  thrust::fill(rmm::exec_policy_nosync(stream,resource),features.begin(),features.end(),0);
  each(open_count,stream,resource,ContainerFacts{nodes,names.data(),features.data()});
  rmm::device_uvector<std::uint32_t> selected(open_count,stream,resource);
  Metadata metadata;
  rmm::device_uvector<Container> containers(open_count,stream,resource);
  rmm::device_uvector<SchemaField> schemas(open_count,stream,resource);
  auto tag=tags.data(); auto name_nodes=names.data(); auto feature_flags=features.data();
  auto selected_end=thrust::copy_if(rmm::exec_policy(stream,resource),indices,indices+open_count,selected.begin(),MetadataKind{bytes,tag,nodes,0});
  auto container_count=selected_end-selected.begin();
  thrust::transform(rmm::exec_policy_nosync(stream,resource),selected.begin(),selected_end,containers.begin(),
    ContainerMetadata{nodes,name_nodes,feature_flags});
  selected_end=thrust::copy_if(rmm::exec_policy(stream,resource),indices,indices+open_count,selected.begin(),MetadataKind{bytes,tag,nodes,1});
  auto schema_count=selected_end-selected.begin();
  thrust::transform(rmm::exec_policy_nosync(stream,resource),selected.begin(),selected_end,schemas.begin(),
    SchemaMetadata{bytes,tag,nodes,Work{work_meter}});
  selected_end=thrust::copy_if(rmm::exec_policy(stream,resource),indices,indices+open_count,selected.begin(),MetadataKind{bytes,tag,nodes,2});
  auto key_set=distinct_keys(bytes,tag,nodes,static_cast<std::uint32_t>(open_count),selected.data(),
    static_cast<std::uint32_t>(selected_end-selected.begin()),std::move(node_text),error,stream,resource);
  auto key_count=key_set.distinct.size();
  metadata.containers.resize(container_count); metadata.schemas.resize(schema_count); metadata.keys.resize(key_count);
  auto copy=[&](auto& host,auto const* device) {
    if (!host.empty()) require_cuda(cudaMemcpyAsync(host.data(),device,host.size()*sizeof(host[0]),cudaMemcpyDeviceToHost,stream.get()),"KML compact metadata");
  };
  try {
    copy(metadata.containers,containers.data()); copy(metadata.schemas,schemas.data()); copy(metadata.keys,key_set.distinct.data());
    require_cuda(cudaStreamSynchronize(stream.get()),"KML compact metadata retire");
  } catch (...) {
    require_cuda(cudaStreamSynchronize(stream.get()),"KML failed metadata download retire");
    throw;
  }
  out.catalog=catalog(descriptor,path,metadata,size);
  rmm::device_uvector<std::uint32_t> layers(open_count,stream,resource),fields(key_count,stream,resource);
  thrust::fill(rmm::exec_policy_nosync(stream,resource),layers.begin(),layers.end(),~std::uint32_t{0});
  std::vector<LayerBinding> host_layers;
  for (std::size_t i=0;i<metadata.containers.size();++i) host_layers.push_back({metadata.containers[i].node,out.catalog.container_layers[i]});
  rmm::device_uvector<LayerBinding> bindings(host_layers.size(),stream,resource);
  try {
    require_cuda(cudaMemcpyAsync(bindings.data(),host_layers.data(),host_layers.size()*sizeof(LayerBinding),cudaMemcpyHostToDevice,stream.get()),"KML layer map");
    each(host_layers.size(),stream,resource,BindLayer{bindings.data(),layers.data()});
    if (key_count) require_cuda(cudaMemcpyAsync(fields.data(),out.catalog.key_fields.data(),key_count*sizeof(std::uint32_t),cudaMemcpyHostToDevice,stream.get()),"KML field map");
    each(open_count,stream,resource,Apply{nodes,layers.data(),key_set.key_of.data(),fields.data()});
    require_cuda(cudaStreamSynchronize(stream.get()),"KML structure publish");
  } catch (...) {
    require_cuda(cudaStreamSynchronize(stream.get()),"KML failed metadata upload retire");
    throw;
  }
  return out;
}
}
