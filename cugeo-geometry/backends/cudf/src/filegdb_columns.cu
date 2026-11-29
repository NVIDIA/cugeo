// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_columns.hpp"
#include "filegdb_variable.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cuda_runtime_api.h>
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>
#include <cstring>
#include <cmath>
#include <limits>
#include <string>

namespace cugeo::geometry::cudf::detail::filegdb {
namespace {
constexpr double kSecondsLimit=static_cast<double>(std::numeric_limits<std::int64_t>::max()/1000);
constexpr std::uint32_t kNone = ~std::uint32_t{0};
struct FieldSpec final {
  FieldType type;
  std::uint32_t null_bit, width, slot;
  std::uint8_t raster_storage;
  std::uint8_t* output{};
  ::cudf::bitmask_type* mask{};
};
enum Error : unsigned { RecordBounds=1, NullMask, VariableLength, FieldBounds, UnknownStorage, InvalidDate, DateRange };
__device__ void fail(unsigned long long* status, std::uint64_t row, unsigned field, Error code) {
  atomicMin(status, (static_cast<unsigned long long>(row)<<32) |
                    (static_cast<unsigned long long>(field)<<8) | code);
}
__device__ bool length(std::uint8_t const* data, std::uint64_t end, std::uint64_t& at,
                       std::uint32_t& bytes) {
  bytes=0;
  for (unsigned shift=0;shift<35;shift+=7) {
    if(at==end)return false;
    auto byte=data[at++];
    if(shift==28 && byte>15)return false;
    bytes|=std::uint32_t(byte&127u)<<shift;
    if(!(byte&128))return true;
  }
  return false;
}
struct Locate final {
  DeviceRecords input;
  FieldSpec const* fields;
  unsigned last, nullable_fields;
  ValueSpan* spans;
  unsigned long long* status;
  __device__ void operator()(std::uint64_t row) const {
    auto const record=input.records[row];
    if(record.offset>input.bytes || record.bytes>input.bytes-record.offset)
      return fail(status,row,0,RecordBounds);
    auto const end=record.offset+record.bytes;
    auto const mask_bytes=(std::uint64_t(nullable_fields)+7)/8;
    if(mask_bytes>record.bytes)return fail(status,row,0,NullMask);
    auto at=record.offset+mask_bytes;
    for(unsigned column=0;column<=last;++column) {
      auto const field=fields[column];
      bool null=field.null_bit!=kNone &&
        (input.data[record.offset+field.null_bit/8] & (1u<<(field.null_bit%8)));
      ValueSpan value{at,0,!null};
      if(!null && field.type!=FieldType::ObjectID) {
        std::uint32_t n=field.width;
        switch(field.type) {
          case FieldType::String: case FieldType::Xml: case FieldType::Binary: case FieldType::Geometry:
            if(!length(input.data,end,at,n))return fail(status,row,column,VariableLength);
            break;
          case FieldType::Raster:
            if(field.raster_storage==1)n=4;
            else if(field.raster_storage<=2) {
              if(!length(input.data,end,at,n))return fail(status,row,column,VariableLength);
            } else return fail(status,row,column,UnknownStorage);
            break;
          case FieldType::Guid: case FieldType::GlobalID:n=16;break;
          default:break;
        }
        if(n>end-at)return fail(status,row,column,FieldBounds);
        value.offset=at;value.bytes=n;at+=n;
      }
      if(field.slot==kNone)continue;
      spans[std::uint64_t(field.slot)*input.rows+row]=value;
      if(!field.output)continue;
      if(null) {
        atomicAdd(status+field.slot+1,1ull);
        continue;
      }
      // Validity is fused with the format walk; nullable rows diverge while
      // traversing variable bodies, so no warp-wide ballot is valid here.
      atomicOr(field.mask+row/32, ::cudf::bitmask_type{1}<<(row%32));
      if(field.type==FieldType::ObjectID) {
        reinterpret_cast<std::int64_t*>(field.output)[row]=record.object_id;
      } else if(field.type==FieldType::Int16) {
        std::int16_t scalar;memcpy(&scalar,input.data+value.offset,sizeof(scalar));
        reinterpret_cast<std::int32_t*>(field.output)[row]=scalar;
      } else if(field.type==FieldType::Float32) {
        float scalar;memcpy(&scalar,input.data+value.offset,sizeof(scalar));
        reinterpret_cast<double*>(field.output)[row]=static_cast<double>(scalar);
      } else if(field.type==FieldType::DateTime) {
        double days;memcpy(&days,input.data+value.offset,sizeof(days));
        if(!isfinite(days))return fail(status,row,column,InvalidDate);
        // Preserve the reference's separate binary64 operations at rounding ties.
        auto const seconds=__dmul_rn(__dmul_rn(__dsub_rn(days,25569.0),3600.0),24.0);
        auto const rounded=floor(__dadd_rn(seconds,0.5));
        // Binary64 rounds INT64_MAX/1000 upward; equality is already outside
        // the signed millisecond range, on both sides of zero.
        if(!isfinite(rounded) || rounded>=kSecondsLimit || rounded<=-kSecondsLimit)
          return fail(status,row,column,DateRange);
        reinterpret_cast<std::int64_t*>(field.output)[row]=static_cast<std::int64_t>(rounded)*1000;
      } else {
        memcpy(field.output+row*field.width,input.data+value.offset,field.width);
      }
    }
  }
};

bool variable_type(FieldType type) noexcept {
  return type==FieldType::String || type==FieldType::Xml || type==FieldType::Binary ||
         type==FieldType::Guid || type==FieldType::GlobalID;
}

::cudf::data_type output_type(FieldType type) {
  switch(type) {
    case FieldType::Int16:return ::cudf::data_type{::cudf::type_id::INT32};
    case FieldType::Int32:return ::cudf::data_type{::cudf::type_id::INT32};
    case FieldType::Float32:return ::cudf::data_type{::cudf::type_id::FLOAT64};
    case FieldType::Float64:return ::cudf::data_type{::cudf::type_id::FLOAT64};
    case FieldType::DateTime:return ::cudf::data_type{::cudf::type_id::TIMESTAMP_MILLISECONDS};
    case FieldType::ObjectID:return ::cudf::data_type{::cudf::type_id::INT64};
    default:throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,"FileGDB demanded attribute type is unsupported");
  }
}
}

void validate_columns(Schema const& schema,std::span<FieldRequest const> requests,
                      std::uint64_t rows) try {
  if(rows>std::uint64_t(std::numeric_limits<::cudf::size_type>::max()))
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,"FileGDB rows exceed libcudf column extent");
  if(schema.fields.size()>65535 || requests.size()>schema.fields.size())
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"FileGDB invalid field selection extent");
  for(auto const& f:schema.fields)
    if(f.null_bit && *f.null_bit>=schema.nullable_fields)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"FileGDB nullable field bit exceeds schema");
  std::vector<bool> seen(schema.fields.size());
  for(auto request:requests) {
    if(request.field>=schema.fields.size() || seen[request.field])
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"FileGDB duplicate or absent demanded field");
    seen[request.field]=true;
    if(request.payload_only)continue;
    auto type=schema.fields[request.field].type;
    if(variable_type(type)) {
      if(rows>=std::uint64_t(std::numeric_limits<::cudf::size_type>::max()))
        throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,"FileGDB variable offsets exceed libcudf child extent");
    } else {(void)output_type(type);}
  }
} catch(HostAllocationFailed const&) {throw;}
  catch(std::bad_alloc const&) {throw HostAllocationFailed("FileGDB column admission allocation failed");}

DecodedColumns read_columns(Schema const& schema,DeviceRecords const& input,
                            std::span<FieldRequest const> requests,::cuda::stream_ref stream,
                            rmm::device_async_resource_ref resource) try {
  validate_columns(schema,requests,input.rows);
  if((input.rows && !input.records) || (input.bytes && !input.data))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,"FileGDB missing device records or bytes");
  DecodedColumns result;
  result.columns.resize(requests.size());
  if(requests.empty())return result;
  std::vector<FieldSpec> fields;
  fields.reserve(schema.fields.size());
  for(auto const& f:schema.fields) {
    fields.push_back({f.type,f.null_bit.value_or(kNone),f.width,kNone,f.raster_storage});
  }
  auto n=static_cast<::cudf::size_type>(input.rows);
  unsigned last=0;
  for(std::size_t slot=0;slot<requests.size();++slot) {
    auto const request=requests[slot];
    auto& field=fields[request.field];field.slot=static_cast<unsigned>(slot);
    last=std::max(last,request.field);
  }
  for(std::size_t slot=0;slot<requests.size();++slot) {
    auto const request=requests[slot];
    auto& field=fields[request.field];
    if(request.payload_only || variable_type(field.type))continue;
    auto type=output_type(field.type);
    result.columns[slot]=::cudf::make_fixed_width_column(type,n,::cudf::mask_state::ALL_NULL,stream,resource);
    auto view=result.columns[slot]->mutable_view();
    field.output=view.head<std::uint8_t>();field.mask=view.null_mask();
  }
  result.spans=rmm::device_buffer{requests.size()*input.rows*sizeof(ValueSpan),stream,resource};
  rmm::device_buffer specs{fields.size()*sizeof(FieldSpec),stream,resource};
  rmm::device_buffer status{(requests.size()+1)*sizeof(unsigned long long),stream,resource};
  std::vector<unsigned long long> host_status(requests.size()+1);
  // All sources/destinations of queued copies are outside this try block.
  // The catch retires their stream before unwinding their owners.
  try {
    require_cuda(cudaMemcpyAsync(specs.data(),fields.data(),specs.size(),cudaMemcpyHostToDevice,stream.get()),"FileGDB field metadata upload");
    require_cuda(cudaMemsetAsync(status.data(),0,status.size(),stream.get()),"FileGDB field counts");
    require_cuda(cudaMemsetAsync(status.data(),0xff,sizeof(unsigned long long),stream.get()),"FileGDB field status");
    if(result.spans.size())require_cuda(cudaMemsetAsync(result.spans.data(),0,result.spans.size(),stream.get()),"FileGDB spans initialize");
    for(auto& column:result.columns) {
      if(column && n)require_cuda(cudaMemsetAsync(column->mutable_view().head<std::uint8_t>(),0,
          input.rows*::cudf::size_of(column->type()),stream.get()),"FileGDB column initialize");
    }
    if(input.rows) {
      thrust::for_each_n(rmm::exec_policy_nosync(stream, resource),
          thrust::make_counting_iterator(std::uint64_t{}), input.rows,
          Locate{input, static_cast<FieldSpec const*>(specs.data()), last, schema.nullable_fields,
                 static_cast<ValueSpan*>(result.spans.data()),
                 static_cast<unsigned long long*>(status.data())});
      require_cuda(cudaGetLastError(),"FileGDB record walk launch");
    }
    require_cuda(cudaMemcpyAsync(host_status.data(),status.data(),status.size(),cudaMemcpyDeviceToHost,stream.get()),"FileGDB record status download");
    require_cuda(cudaStreamSynchronize(stream.get()),"FileGDB record walk retire");
  } catch(...) {
    require_cuda(cudaStreamSynchronize(stream.get()),"FileGDB failed record walk retire");
    throw;
  }
  if(host_status[0]!=~0ull) {
    auto code=host_status[0]&255;
    if(code==DateRange)throw StatusError(CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE,"timestamp out of range");
    throw StatusError(code==UnknownStorage?CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE:CUGEO_GEOMETRY_CUDF_IO_ERROR,
        "FileGDB field span failed at selected row "+std::to_string(host_status[0]>>32)+
        " field "+std::to_string((host_status[0]>>8)&0xffffff));
  }
  for(std::size_t j=0;j<result.columns.size();++j)
    if(result.columns[j])result.columns[j]->set_null_count(static_cast<::cudf::size_type>(host_status[j+1]));
  std::vector<VariableRequest> variable;
  std::vector<std::size_t> slots;
  variable.reserve(requests.size()); slots.reserve(requests.size());
  for (std::size_t j = 0; j < requests.size(); ++j) {
    if (requests[j].payload_only || result.columns[j]) continue;
    variable.push_back({input.rows ? static_cast<ValueSpan const*>(result.spans.data()) + j * input.rows : nullptr,
                        schema.fields[requests[j].field].type});
    slots.push_back(j);
  }
  if (!variable.empty()) {
    auto decoded = read_variables(input, variable, schema.strings_utf8(), stream, resource);
    result.text_contains_nul = decoded.text_contains_nul;
    for (std::size_t j = 0; j < slots.size(); ++j)
      result.columns[slots[j]] = std::move(decoded.columns[j]);
  }
  return result;
} catch(rmm::out_of_memory const&) {throw;}
  catch(HostAllocationFailed const&) {throw;}
  catch(std::bad_alloc const&) {throw HostAllocationFailed("FileGDB attribute host allocation failed");}

}
