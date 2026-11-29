// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "filegdb_columns.hpp"
#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "filegdb_sparse_device_source.hpp"
#include <cudf/utilities/traits.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/cuda_stream.hpp>
#include <algorithm>
#include <cstdlib>
#include <string_view>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>

using namespace cugeo::geometry::cudf::detail;
namespace fg = cugeo::geometry::cudf::detail::filegdb;
inline std::vector<std::uint8_t> read(std::string const& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("missing input");
  return {std::istreambuf_iterator<char>(in), {}};
}
inline void hex(std::uint8_t const* data, std::size_t bytes) {
  for (std::size_t i=0;i<bytes;++i) std::cout << std::hex << std::setw(2) << std::setfill('0') << unsigned(data[i]);
  std::cout << std::dec;
}
inline int run_filegdb_column_test(int argc,char** argv) try {
  if(argc<4)throw std::runtime_error("table index mode [fields]");
  auto table=read(argv[1]), index=read(argv[2]);
  auto header=fg::parse_table_header(table,table.size());
  std::uint32_t bytes=0;
  for(unsigned i=0;i<4;++i)bytes|=std::uint32_t(table.at(header.descriptor_offset+i))<<(8*i);
  auto schema=fg::parse_schema(header,std::span(table).subspan(header.descriptor_offset,bytes+4));
  auto rows=fg::parse_index(schema,index,[&](auto at,auto out){std::copy_n(table.data()+at,out.size(),out.data());});
  std::string mode=argv[3];
  if(mode=="empty")rows.clear();
  if(mode=="last")rows={rows.back()};
  if(mode=="nulls")rows={rows.at(1)};
  if(mode=="reverse")std::reverse(rows.begin(),rows.end());
  if(mode=="bad-span")rows.at(0).bytes=0xffffffff;
  if(mode=="short-mask")rows.at(0).bytes=0;
  if(mode=="short-field")rows.at(0).bytes=(schema.nullable_fields+7)/8+1;
  if(mode=="bad-variable") {
    // The control changes original bytes; independent callers select a leading variable field.
    auto at=rows.at(0).offset+(schema.nullable_fields+7)/8;
    std::fill_n(table.data()+at,5,0xff);
  }
  std::vector<fg::FieldRequest> requests;
  for(int arg=4;arg<argc;++arg) {
    std::string name=argv[arg];bool payload=name.starts_with("p:");
    if(payload)name.erase(0,2);
    auto f=std::find_if(schema.fields.begin(),schema.fields.end(),[&](auto const& field){return field.name==name;});
    if(f==schema.fields.end())throw std::runtime_error("absent request");
    requests.push_back({static_cast<std::uint32_t>(f-schema.fields.begin()),payload});
  }
  rmm::cuda_stream stream;
  rmm::mr::cuda_memory_resource resource;
  std::unique_ptr<SparseDeviceSource> sparse;
  std::uint64_t source_bias=0;
  if(mode=="high") {
    require_cuda(cudaFree(nullptr),"test context");
    int device{};require_cuda(cudaGetDevice(&device),"test device");
    sparse=std::make_unique<SparseDeviceSource>(table.size(),device);
    source_bias=sparse->offset;
    for(auto& row:rows)row.offset+=source_bias;
  }
  rmm::device_buffer device_table{mode=="high"?0:table.size(),::cuda::stream_ref{stream},resource};
  auto* source=sparse?sparse->data():static_cast<std::uint8_t*>(device_table.data());
  rmm::device_buffer device_rows{rows.size()*sizeof(fg::RowSpan),::cuda::stream_ref{stream},resource};
  require_cuda(cudaMemcpyAsync(source+source_bias,table.data(),table.size(),cudaMemcpyHostToDevice,stream.value()),"test upload");
  if(!rows.empty())require_cuda(cudaMemcpyAsync(device_rows.data(),rows.data(),device_rows.size(),cudaMemcpyHostToDevice,stream.value()),"test rows");
  std::optional<rmm::mr::limiting_resource_adaptor> limited;
  if(mode=="variable-row-limit" || mode=="allocation")limited.emplace(resource,0);
  auto selected_resource=limited?rmm::device_async_resource_ref{*limited}:rmm::device_async_resource_ref{resource};
  auto decoded=fg::read_columns(schema,{source,table.size()+source_bias,static_cast<fg::RowSpan const*>(device_rows.data()),mode=="row-limit"?std::uint64_t{1}<<31:mode=="variable-row-limit"?(std::uint64_t{1}<<31)-1:rows.size()},requests,::cuda::stream_ref{stream},selected_resource);
  std::vector<fg::ValueSpan> spans(requests.size()*rows.size());
  if(!spans.empty())require_cuda(cudaMemcpyAsync(spans.data(),decoded.spans.data(),decoded.spans.size(),cudaMemcpyDeviceToHost,stream.value()),"test spans");
  require_cuda(cudaStreamSynchronize(stream.value()),"test span retire");
  for(std::size_t slot=0;slot<requests.size();++slot) {
    auto const& field=schema.fields[requests[slot].field];
    std::cout << "F " << slot << ' ';hex(reinterpret_cast<std::uint8_t const*>(field.name.data()),field.name.size());std::cout << ' ' << unsigned(field.type) << '\n';
    auto const& column=decoded.columns[slot];
    std::vector<std::uint8_t> values;
    std::vector<::cudf::bitmask_type> mask;
    std::size_t width=0;
    std::vector<std::int64_t> offsets;
    if(column) {
      auto kind=field.type;
      if(kind==fg::FieldType::DateTime) {
        if(column->type().id()!=::cudf::type_id::TIMESTAMP_MILLISECONDS)throw std::runtime_error("timestamp representation");
      } else if(kind==fg::FieldType::Int16 || kind==fg::FieldType::Int32) {
        if(column->type().id()!=::cudf::type_id::INT32)throw std::runtime_error("integer representation");
      } else if(kind==fg::FieldType::Float32 || kind==fg::FieldType::Float64) {
        if(column->type().id()!=::cudf::type_id::FLOAT64)throw std::runtime_error("floating representation");
      } else if(kind==fg::FieldType::ObjectID) {
        if(column->type().id()!=::cudf::type_id::INT64)throw std::runtime_error("ObjectID representation");
      } else if(kind==fg::FieldType::Binary) {
        if(column->type().id()!=::cudf::type_id::LIST || column->child(1).type().id()!=::cudf::type_id::UINT8)
          throw std::runtime_error("binary representation");
      } else if(kind==fg::FieldType::String || kind==fg::FieldType::Xml || kind==fg::FieldType::Guid || kind==fg::FieldType::GlobalID) {
        if(column->type().id()!=::cudf::type_id::STRING)throw std::runtime_error("text representation");
      }
      auto view=column->view();
      auto const id=column->type().id();
      auto const* canonical=id==::cudf::type_id::INT64?"int64":
          id==::cudf::type_id::STRING?"string":
          id==::cudf::type_id::TIMESTAMP_MILLISECONDS?"timestamp[ms]":"other";
      std::cout << "T " << slot << ' ' << canonical << ' ' << field.nullable << '\n';
      bool variable=column->type().id()==::cudf::type_id::STRING || column->type().id()==::cudf::type_id::LIST;
      mask.resize((rows.size()+31)/32);
      if(variable) {
        offsets.resize(rows.size()+1);
        auto const child=view.child(0);
        if(child.type().id()==::cudf::type_id::INT64) {
          require_cuda(cudaMemcpyAsync(offsets.data(),child.head<std::int64_t>(),offsets.size()*8,cudaMemcpyDeviceToHost,stream.value()),"test wide offsets");
          require_cuda(cudaStreamSynchronize(stream.value()),"test wide offsets retire");
        } else {
          std::vector<std::int32_t> narrow(offsets.size());
          require_cuda(cudaMemcpyAsync(narrow.data(),child.head<std::int32_t>(),narrow.size()*4,cudaMemcpyDeviceToHost,stream.value()),"test offsets");
          require_cuda(cudaStreamSynchronize(stream.value()),"test offsets retire");
          std::copy(narrow.begin(),narrow.end(),offsets.begin());
        }
        values.resize(offsets.back());
        // text_offsets.hpp defines the existing threshold-controlled child width.
        auto const* threshold=std::getenv("LIBCUDF_LARGE_STRINGS_THRESHOLD");
        if(column->type().id()==::cudf::type_id::STRING && threshold && std::string_view(threshold)=="1" && !values.empty() && child.type().id()!=::cudf::type_id::INT64)
          throw std::runtime_error("requested Int64 text offsets were not exercised");
        auto const* data=column->type().id()==::cudf::type_id::LIST ? view.child(1).head<std::uint8_t>() : view.head<std::uint8_t>();
        if(!values.empty())require_cuda(cudaMemcpyAsync(values.data(),data,values.size(),cudaMemcpyDeviceToHost,stream.value()),"test variable values");
      } else {
        width=::cudf::size_of(column->type());values.resize(rows.size()*width);
        if(!values.empty())require_cuda(cudaMemcpyAsync(values.data(),view.head<std::uint8_t>(),values.size(),cudaMemcpyDeviceToHost,stream.value()),"test values");
      }
      if(!mask.empty())require_cuda(cudaMemcpyAsync(mask.data(),column->view().null_mask(),mask.size()*4,cudaMemcpyDeviceToHost,stream.value()),"test validity");
      require_cuda(cudaStreamSynchronize(stream.value()),"test values retire");
      std::cout << "C " << slot << ' ' << column->size() << ' ' << column->null_count() << '\n';
    }
    for(std::size_t row=0;row<rows.size();++row) {
      auto const& span=spans[slot*rows.size()+row];
      bool valid=column ? bool(mask[row/32]&(1u<<(row%32))) : span.valid;
      std::cout << "V " << slot << ' ' << rows[row].object_id << ' ' << valid << ' ';
      if(valid) {
        if(column) {
          auto begin=offsets.empty()?row*width:static_cast<std::size_t>(offsets[row]);
          auto size=offsets.empty()?width:static_cast<std::size_t>(offsets[row+1]-offsets[row]);
          if(size)hex(values.data()+begin,size);
        }
        else hex(table.data()+span.offset-source_bias,span.bytes);
      } else std::cout << '-';
      std::cout << '\n';
    }
  }
  std::cout << "PASS\n";
  return 0;
} catch(StatusError const& error) {
    if(error.status()==CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE && std::string_view(error.what())!="timestamp out of range") {
      std::cerr << "unexpected timestamp range diagnostic: " << error.what() << '\n';return 1;
    }
    std::cout << "STATUS " << error.status() << '\n'; return 0;
  }
  catch(rmm::out_of_memory const& error) { std::cout << "STATUS " << allocation_failure_status(error) << '\n'; return 0; }
  catch(std::exception const& error) { std::cerr << error.what() << '\n';return 1; }
