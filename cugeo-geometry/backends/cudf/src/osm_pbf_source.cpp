// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "osm_pbf_device.cuh"
#include "api_boundary.hpp"
#include "decode_rejections.hpp"
#include "context_core.hpp"
#include "cuda_failure.hpp"
#include "file_staging.hpp"
#include "kvikio_setup.hpp"
#include "native_context_state.hpp"
#include "process_identity.hpp"
#include "runtime_bridge.hpp"
#include "source_columns_table.hpp"
#include "source_metadata.hpp"
#include "spatial_status.hpp"
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <rmm/error.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
namespace cugeo::geometry::cudf::detail {
namespace {
namespace osm=osm_pbf;
using ProfileClock=std::chrono::steady_clock;
bool profile_enabled()noexcept {
  auto const* flag=std::getenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE");return flag&&flag[0]=='1'&&flag[1]=='\0';
}
ProfileClock::time_point profile_stamp(bool enabled)noexcept{return enabled?ProfileClock::now():ProfileClock::time_point{};}
double profile_ms(ProfileClock::time_point a,ProfileClock::time_point b)noexcept{return std::chrono::duration<double,std::milli>(b-a).count();}
template<class Work> cugeo_geometry_cudf_status osm_boundary(cugeo_geometry_cudf_diagnostic* diagnostic,Work&& work)noexcept {
  return boundary(diagnostic,[&]{try{work();}catch(rmm::out_of_memory const&){throw;}catch(HostAllocationFailed const&){throw;}
    catch(std::bad_alloc const&){throw HostAllocationFailed("OSM PBF source host allocation failed");}});
}
std::string text(cugeo_geometry_cudf_bytes b,char const* subject) {
  require_bytes(b,CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES,true,subject);std::string s(reinterpret_cast<char const*>(b.data),b.size);
  if(s.find('\0')!=s.npos)throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,subject);
  return s;
}
struct OsmOpened {
  std::string path,layer_name;osm::Layer layer{};int fd{-1};struct stat snapshot{};
  NativeContextState* native{};osm::Catalog catalog;std::unique_ptr<osm::Data> data;std::vector<SourceColumnMetadata> columns;
  ~OsmOpened() {
    if(fd>=0)close(fd);
    if(!data)return;
    try{auto scope=native->primary_scope();require_cuda(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(native->execution_stream())),"OSM PBF source retirement");data.reset();scope.finish();}
    catch(...){native->quarantine_pending_work();(void)data.release();}
  }
  void check()const {
    struct stat current{};
    if(stat(path.c_str(),&current)||current.st_dev!=snapshot.st_dev||current.st_ino!=snapshot.st_ino||current.st_size!=snapshot.st_size||
       current.st_mtim.tv_sec!=snapshot.st_mtim.tv_sec||current.st_mtim.tv_nsec!=snapshot.st_mtim.tv_nsec||
       current.st_ctim.tv_sec!=snapshot.st_ctim.tv_sec||current.st_ctim.tv_nsec!=snapshot.st_ctim.tv_nsec)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,"OSM PBF source changed");
  }
};
std::uint32_t family(osm::Layer layer) {
  switch(layer){case osm::Layer::points:return CUGEO_GEOMETRY_CUDA_FAMILY_POINT;case osm::Layer::lines:return CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING;
    case osm::Layer::multilinestrings:return CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING;case osm::Layer::multipolygons:return CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;default:return CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION;}
}
}
}
struct cugeo_geometry_cudf_osm_pbf_source final:cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_context* context;std::uint64_t creator_pid;std::unique_ptr<cugeo::geometry::cudf::detail::OsmOpened> opened;
  cugeo_geometry_cudf_osm_pbf_source(std::pmr::memory_resource* resource,cugeo_geometry_cudf_context* owner,std::unique_ptr<cugeo::geometry::cudf::detail::OsmOpened> state)
    :RefCounted(resource),context(owner),creator_pid(cugeo::geometry::cudf::detail::current_process_id()),opened(std::move(state)){context->retain();}
  std::pmr::memory_resource* resource_for_destroy()const noexcept{return resource();}
  void destroy()noexcept override {auto* owner=context;cugeo::geometry::cudf::detail::destroy_object(this);owner->release();}
};
namespace cugeo::geometry::cudf::detail {
cugeo_geometry_cudf_status runtime_osm_pbf_source_open(cugeo_geometry_cudf_context* context,cugeo_geometry_cudf_osm_pbf_source_desc const* desc,cugeo_geometry_cudf_osm_pbf_source** output,cugeo_geometry_cudf_diagnostic* diagnostic)noexcept {
  return osm_boundary(diagnostic,[&]{
    if(!context||!desc||!output||context->creator_pid()!=current_process_id())throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"OSM PBF source open");
    require_header(*desc,"OSM PBF descriptor");if(!reserved_zero(desc->reserved,std::size(desc->reserved)))throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,"OSM PBF descriptor");
    bool profile=profile_enabled();
    auto stamp=[&]{return profile_stamp(profile);};
    auto started=stamp();
    auto opened=std::make_unique<OsmOpened>();opened->path=text(desc->path,"OSM PBF local path");opened->layer_name=text(desc->layer,"OSM PBF exact logical layer");
    std::vector<std::string> names{"points","lines","multilinestrings","multipolygons","other_relations"};auto found=std::find(names.begin(),names.end(),opened->layer_name);
    if(found==names.end())throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"OSM PBF exact logical layer is absent");
    opened->layer=static_cast<osm::Layer>(found-names.begin());
    opened->fd=::open(opened->path.c_str(),O_RDONLY|O_CLOEXEC);
    if(opened->fd<0||fstat(opened->fd,&opened->snapshot))throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,"OSM PBF local file cannot be opened");
    opened->catalog=osm::catalog(opened->fd);auto framed=stamp();
    auto* native=static_cast<NativeContextState*>(context->native_state());if(!native)throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL,"OSM PBF native context");opened->native=native;
    auto scope=native->primary_scope();auto stream=::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};auto resource=native->input_resource();
    configure_kvikio_once(*native);opened->data=std::make_unique<osm::Data>(stream,resource);
    struct Run { std::uint64_t offset, size, destination; };
    std::vector<Run> runs;
    std::uint64_t staged_size{};
    for(auto& blob:opened->catalog.blobs) {
      auto physical=blob.input;
      bool adjacent=!runs.empty()&&physical>=runs.back().offset+runs.back().size&&
        physical-runs.back().offset-runs.back().size<=kFileStagingChunkBytes;
      if(adjacent) {
        auto& run=runs.back();auto extra=physical-run.offset-run.size+blob.input_size;
        run.size+=extra;staged_size+=extra;blob.input=run.destination+physical-run.offset;
      } else {
        blob.input=staged_size;runs.push_back({physical,blob.input_size,staged_size});staged_size+=blob.input_size;
      }
    }
    auto planned=stamp();
    rmm::device_buffer staged(staged_size,stream,resource);
    auto source=::cudf::io::datasource::create("/proc/self/fd/"+std::to_string(opened->fd));
    auto chunk=std::min(std::max<std::uint64_t>(staged_size,1),kFileStagingChunkBytes);
    FileStager transfer{*source,chunk,false,stream,"OSM PBF coalesced payload staging",FileStager::Destination::disjoint};
    for(auto const& run:runs)for(std::uint64_t at=0;at<run.size;){auto n=std::min(chunk,run.size-at);transfer.copy(run.offset+at,n,static_cast<std::uint8_t*>(staged.data())+run.destination+at);at+=n;}
    transfer.finish();
    if(profile)require_cuda(cudaStreamSynchronize(stream.get()),"OSM PBF profiled staging completion");
    auto staged_at=stamp();
    osm::decode(*opened->data,staged,opened->catalog,stream,resource);auto decoded=stamp();
    osm::assemble(*opened->data,opened->layer,stream,resource);auto assembled=stamp();
    for(auto name:osm::fields(opened->layer)) {
      SourceColumnMetadata field;field.name=name;bool numeric=field.name=="z_order";field.logical_type=numeric?CUGEO_GEOMETRY_CUDF_TYPE_INT32:CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
      field.source_type=numeric?CUGEO_GEOMETRY_CUDF_SOURCE_INT32:CUGEO_GEOMETRY_CUDF_SOURCE_TEXT;field.nullable=!numeric;field.type_digest=source_type_digest(field);opened->columns.push_back(std::move(field));
    }
    SourceColumnMetadata g;g.name="geometry";g.logical_type=CUGEO_GEOMETRY_CUDF_TYPE_BINARY;g.source_type=CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;g.geometry=true;g.geometry_family_mask=family(opened->layer);
    g.geometry_axes=CUGEO_GEOMETRY_CUDF_AXES_XY;g.geometry_srid=4326;g.geometry_encoding="OSM PBF";g.geometry_crs="OGC:CRS84";g.geometry_crs_format=CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_TEXT;g.geometry_crs_state=CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER;g.geometry_edges=CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR;
    g.type_digest=source_type_digest(g);opened->columns.push_back(std::move(g));opened->check();scope.finish();
    *output=allocate_object<cugeo_geometry_cudf_osm_pbf_source>(context->memory_resource(),context,std::move(opened));
    if(profile) {
      auto published=stamp();auto const& o=*(*output)->opened;
      std::uint64_t compressed{},raw{};
      for(auto const& blob:o.catalog.blobs)(blob.compressed?compressed:raw)+=blob.input_size;
      std::fprintf(stderr,"{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"osm_pbf_source\",\"layer\":\"%s\","
        "\"host_framing_ms\":%.6f,\"setup_planning_ms\":%.6f,\"staging_ms\":%.6f,\"decode_ms\":%.6f,"
        "\"assembly_ms\":%.6f,\"host_publication_ms\":%.6f,\"file_bytes\":%llu,\"compressed_payload_bytes\":%llu,"
        "\"raw_payload_bytes\":%llu,\"staged_bytes\":%llu,\"expanded_payload_bytes\":%llu,\"way_node_references\":%llu,"
        "\"relation_members\":%llu,\"expanded_coordinate_pairs\":%llu}\n",
        o.layer_name.c_str(),profile_ms(started,framed),profile_ms(framed,planned),profile_ms(planned,staged_at),profile_ms(staged_at,decoded),
        profile_ms(decoded,assembled),profile_ms(assembled,published),static_cast<unsigned long long>(o.catalog.file_bytes),
        static_cast<unsigned long long>(compressed),static_cast<unsigned long long>(raw),static_cast<unsigned long long>(staged_size),
        static_cast<unsigned long long>(o.catalog.expanded_bytes),static_cast<unsigned long long>(o.data->refs.size()),
        static_cast<unsigned long long>(o.data->members.size()),static_cast<unsigned long long>(o.data->coords.size()));
    }
  });
}
void runtime_osm_pbf_source_retain(cugeo_geometry_cudf_osm_pbf_source* s)noexcept{if(s&&s->creator_pid==current_process_id())s->retain();}
void runtime_osm_pbf_source_release(cugeo_geometry_cudf_osm_pbf_source* s)noexcept{if(s&&s->creator_pid==current_process_id())s->release();}
cugeo_geometry_cudf_status runtime_osm_pbf_source_get_info(cugeo_geometry_cudf_osm_pbf_source* s,cugeo_geometry_cudf_osm_pbf_source_info* out,cugeo_geometry_cudf_diagnostic* diagnostic)noexcept {
  return osm_boundary(diagnostic,[&]{if(!s||!out||s->creator_pid!=current_process_id())throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"OSM PBF source info");
    auto const& o=*s->opened;out->row_count=o.data->rows;out->column_count=o.columns.size();out->file_bytes=o.catalog.file_bytes;out->family_mask=family(o.layer);out->axes=CUGEO_GEOMETRY_CUDF_AXES_XY;out->path=borrowed_bytes(o.path);out->layer=borrowed_bytes(o.layer_name);});
}
cugeo_geometry_cudf_status runtime_osm_pbf_source_get_column_info(cugeo_geometry_cudf_osm_pbf_source* s,std::uint64_t ordinal,cugeo_geometry_cudf_parquet_column_info* out,cugeo_geometry_cudf_diagnostic* diagnostic)noexcept {
  return osm_boundary(diagnostic,[&]{if(!s||!out||s->creator_pid!=current_process_id()||ordinal>=s->opened->columns.size())throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"OSM PBF source column info");write_source_column_info(s->opened->columns[ordinal],ordinal,out);});
}
cugeo_geometry_cudf_status runtime_osm_pbf_source_read(cugeo_geometry_cudf_osm_pbf_source* s,cugeo_geometry_cudf_parquet_projection const* projection,cugeo_geometry_cudf_parquet_row_range const* range,
    std::uint32_t kind,void const* identity,cugeo_geometry_cudf_decode_options geometry_options,cugeo_geometry_cudf_decode_rejections* geometry_rejections,
    cugeo_geometry_cudf_table** output,void** geometry,void* geometry_info,cugeo_geometry_cudf_diagnostic* diagnostic)noexcept {
  return osm_boundary(diagnostic,[&]{
    if(!s||!projection||!output||s->creator_pid!=current_process_id())throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"OSM PBF source read");
    bool wants=geometry!=nullptr;
    if(wants!=(identity!=nullptr)||wants!=(geometry_info!=nullptr)||(!wants&&kind))throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"OSM PBF geometry request");
    auto const admit=admit_rejected(geometry_options,geometry_rejections,"OSM PBF geometry decode");
    if(admit&&!wants)throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"OSM PBF rejection admission requires geometry");
    PendingRejections rejections;
    require_header(*projection,"OSM PBF projection");if(!reserved_zero(projection->reserved,std::size(projection->reserved)))throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,"OSM PBF projection");
    auto& o=*s->opened;o.check();auto first=range?range->first_row:0;auto count=range?range->row_count:o.data->rows;
    if(range){require_header(*range,"OSM PBF row range");if(!reserved_zero(range->reserved,std::size(range->reserved)))throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,"OSM PBF row range");}
    if(first>o.data->rows||count>o.data->rows-first||(projection->column_count==0)!=(projection->columns==nullptr)||projection->column_count>o.columns.size())throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"OSM PBF projection or row range");
    if(wants&&o.layer==osm::Layer::other_relations)throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,"OSM PBF collection geometry capability");
    auto* native=o.native;auto scope=native->primary_scope();auto stream=::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
    if(count>native->maximum_rows())throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,"OSM PBF selection exceeds context rows");
    auto input=projection->input_id.size?text(projection->input_id,"OSM PBF input identity"):o.path+":"+o.layer_name;
    auto domain=projection->row_domain_name.size?text(projection->row_domain_name,"OSM PBF row domain"):input;
    SourceTableMetadata selected;selected.path=o.path;selected.paths={o.path};selected.row_range=true;selected.dataset_row_count=o.data->rows;selected.first_source_row=first;
    bool profile=profile_enabled();auto started=profile_stamp(profile);
    std::vector<unsigned> fields;
    for(std::uint64_t i=0;i<projection->column_count;++i){auto name=text(projection->columns[i],"OSM PBF projected field");auto f=std::find_if(o.columns.begin(),o.columns.end(),[&](auto const& c){return c.name==name;});
      if(f==o.columns.end())throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"OSM PBF projected field is absent");
      if(f->geometry)throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,"OSM PBF geometry has no raw byte representation");
      if(std::any_of(selected.columns.begin(),selected.columns.end(),[&](auto const& c){return c.name==name;}))throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"OSM PBF duplicate projected field");
      fields.push_back(static_cast<unsigned>(f-o.columns.begin()));selected.columns.push_back(*f);
    }
    auto columns=osm::columns(*o.data,o.layer,first,count,fields,stream,native->input_resource());
    if(profile)require_cuda(cudaStreamSynchronize(stream.get()),"OSM PBF profiled attribute completion");
    auto attributes_done=profile_stamp(profile);
    Unpublished<cugeo_geometry_cuda_geometry,&cugeo_geometry_cuda_geometry_release> decoded;auto info=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    if(wants){std::memcpy(&info,geometry_info,sizeof(info));auto id=*static_cast<cugeo_geometry_cuda_geometry_identity const*>(identity);if(id.srid!=4326)throw StatusError(CUGEO_GEOMETRY_CUDF_SRID_MISMATCH,"OSM PBF longitude/latitude SRID 4326");
      auto bytes=osm::wkb(*o.data,o.layer,first,count,stream,native->input_resource());auto desc=CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
      desc.kind=kind;desc.declared_family_mask=family(o.layer);desc.flags=CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64;desc.rows=count;desc.payload=static_cast<std::uint8_t const*>(bytes.chars.data());desc.payload_bytes=bytes.chars.size();
      desc.offsets=static_cast<std::int32_t const*>(bytes.offsets.data());desc.offsets_bytes=bytes.offsets.size();desc.validity_encoding=CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID;desc.identity=id;
      desc.cuda_context=native->cuda_context();desc.producer_stream=native->execution_stream();desc.device_ordinal=native->device_ordinal();
      auto decode_diag=CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);void* raw{};
      cugeo_geometry_cudf_status status=CUGEO_GEOMETRY_CUDF_SUCCESS;
      if(admit){WkbRejections feedback;
        decoded=Unpublished<cugeo_geometry_cuda_geometry,&cugeo_geometry_cuda_geometry_release>{decode_wkb_admitted(*native,desc,&info,feedback)};
        if(feedback.mask)rejections.hold(*s->context,std::move(feedback.mask),count,feedback.flagged,
            feedback.status,feedback.message,CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS);}
      else {status=runtime_context_decode_wkb_device(s->context,&desc,0,nullptr,&raw,&info,&decode_diag);
        decoded=Unpublished<cugeo_geometry_cuda_geometry,&cugeo_geometry_cuda_geometry_release>{static_cast<cugeo_geometry_cuda_geometry*>(raw)};}
      if(status!=CUGEO_GEOMETRY_CUDF_SUCCESS)throw StatusError(status,decode_diag.message);
    }
    auto geometry_done=profile_stamp(profile);
    auto table=source_columns_table(s->context,*native,std::move(selected),input,domain,std::move(columns),count,stream);
    require_cuda(cudaStreamSynchronize(stream.get()),"OSM PBF read completion");o.check();scope.finish();table.publish(output);
    if(wants){std::memcpy(geometry_info,&info,sizeof(info));decoded.publish(geometry);}
    if(admit)rejections.publish(*geometry_rejections);
    if(profile)std::fprintf(stderr,"{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"osm_pbf_read\",\"layer\":\"%s\","
      "\"rows\":%llu,\"ordinary_columns\":%llu,\"geometry_requested\":%s,\"attributes_ms\":%.6f,"
      "\"geometry_materialization_ms\":%.6f,\"table_publication_ms\":%.6f}\n",o.layer_name.c_str(),
      static_cast<unsigned long long>(count),static_cast<unsigned long long>(projection->column_count),wants?"true":"false",
      profile_ms(started,attributes_done),profile_ms(attributes_done,geometry_done),profile_ms(geometry_done,profile_stamp(profile)));
  });
}
}
