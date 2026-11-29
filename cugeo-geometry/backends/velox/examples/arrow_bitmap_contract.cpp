// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: independent packed Arrow boolean/sliced validity import checks.
// Does not own: bitmap conversion, allocator policy or production admission.
#include <cugeo/geometry/cuda/arrow_c_device.h>
#include <cudf/interop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/transform.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <cuda_runtime_api.h>
#include <iostream>
#include <future>
#include <stdexcept>
#include <vector>
namespace {
void check(bool value,const char* message) { if (!value) throw std::runtime_error(message); }
void runtime(cudaError_t status) { check(status==cudaSuccess,cudaGetErrorString(status)); }
void import(int64_t count,int64_t offset,bool unknownNulls,::cuda::stream_ref stream,
            rmm::device_async_resource_ref mr) {
  const auto bytes=(count+offset+7)/8;
  std::vector<uint8_t> data(bytes,0),valid(bytes,0);
  int64_t nulls=0;
  for (int64_t i=0;i<count+offset;++i) {
    if (i%3==1) data[i/8]|=uint8_t(1u<<(i%8));
    if (i%5!=2) valid[i/8]|=uint8_t(1u<<(i%8));
    else if (i>=offset) ++nulls;
  }
  ArrowSchema schema{}; schema.format="b"; schema.flags=2;
  schema.release=[](ArrowSchema* value){value->release=nullptr;};
  const void* buffers[]={valid.data(),data.data()};
  ArrowArray array{}; array.length=count; array.offset=offset;
  array.null_count=unknownNulls ? -1 : nulls; array.n_buffers=2; array.buffers=buffers;
  array.release=[](ArrowArray* value){value->release=nullptr;};
  auto column=::cudf::from_arrow_column(&schema,&array,stream,mr);
  // Public copies may read the whole padded validity allocation.
  ::cudf::column copy(column->view(),stream,mr);
  std::vector<uint8_t> output(count);
  std::vector<::cudf::bitmask_type> mask((count+31)/32);
  runtime(cudaMemcpyAsync(output.data(),copy.view().data<bool>(),count,
                          cudaMemcpyDeviceToHost,stream.get()));
  if (copy.nullable()) runtime(cudaMemcpyAsync(mask.data(),copy.view().null_mask(),
      mask.size()*sizeof(::cudf::bitmask_type),cudaMemcpyDeviceToHost,stream.get()));
  stream.sync();
  check(copy.size()==count && copy.null_count()==nulls,"Arrow bitmap row/null count");
  for (int64_t i=0;i<count;++i) {
    check(output[i]==((i+offset)%3==1),"Arrow packed boolean slice value");
    const bool actual=!copy.nullable() || ((mask[i/32]>>(i%32))&1);
    check(actual==((i+offset)%5!=2),"Arrow sliced validity value");
  }
  // Packed-mask producers initialize logical words; exercise consumers without
  // assuming their arbitrary allocation padding has been written.
  auto packed=::cudf::bools_to_mask(copy.view(),stream,mr);
  auto cloned=::cudf::copy_bitmask(static_cast<const ::cudf::bitmask_type*>(packed.first->data()),
                                0,count,stream,mr);
  std::vector<uint8_t> padded(cloned.size());
  runtime(cudaMemcpyAsync(padded.data(),cloned.data(),cloned.size(),
                          cudaMemcpyDeviceToHost,stream.get()));
  stream.sync();
  for (size_t i=((count+31)/32)*sizeof(::cudf::bitmask_type);i<padded.size();++i)
    check(padded[i]==0,"cloned mask padding must be initialized");
  check(array.release && schema.release,"Arrow borrow consumed fixture owners");
}
void copyNullableStrings(::cuda::stream_ref stream,rmm::device_async_resource_ref mr) {
  constexpr int32_t rows=33;
  std::vector<int32_t> offsets(rows+1);
  std::string chars;
  std::vector<::cudf::bitmask_type> validity((rows+31)/32,0);
  int64_t nulls=0;
  for (int32_t row=0;row<rows;++row) {
    offsets[row]=chars.size(); chars.append(3,char('a'+row%26));
    if (row%5==2) ++nulls; else validity[row/32]|=uint32_t{1}<<(row%32);
  }
  offsets[rows]=chars.size();
  ArrowSchema schema{}; schema.format="u"; schema.flags=2;
  schema.release=[](ArrowSchema* value){value->release=nullptr;};
  const void* buffers[]={validity.data(),offsets.data(),chars.data()};
  ArrowArray array{}; array.length=rows; array.null_count=nulls;
  array.n_buffers=3;array.buffers=buffers;
  array.release=[](ArrowArray* value){value->release=nullptr;};
  auto strings=::cudf::from_arrow_column(&schema,&array,stream,mr);
  auto keep=::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8},rows,
                                     ::cudf::mask_state::UNALLOCATED,stream,mr);
  runtime(cudaMemsetAsync(keep->mutable_view().data<bool>(),1,rows,stream.get()));
  auto copied=::cudf::apply_retention_mask(::cudf::table_view({strings->view()}),keep->view(),stream,mr);
  auto exported=::cudf::to_arrow_host(copied->view().column(0),stream,mr);
  stream.sync();
  const auto& result=exported->array;
  check(result.length==rows && result.null_count==nulls,"nullable string copy row/null count");
  const auto* mask=static_cast<const uint8_t*>(result.buffers[0]);
  const auto* ends=static_cast<const int32_t*>(result.buffers[1]);
  const auto* bytes=static_cast<const char*>(result.buffers[2]);
  for (int32_t row=0;row<rows;++row) {
    const bool valid=row%5!=2;
    check(bool((mask[row/8]>>(row%8))&1)==valid,"nullable string copy validity");
    if (valid) check(std::string(bytes+ends[row],bytes+ends[row+1])==std::string(3,char('a'+row%26)),
                     "nullable string copy payload");
  }
}
void exportNullable(int32_t count,int32_t offset,::cuda::stream_ref stream,
                    rmm::device_async_resource_ref mr) {
  const auto rows=count+offset;
  auto column=::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::FLOAT64},rows,
                                        ::cudf::mask_state::UNINITIALIZED,stream,mr);
  std::vector<::cudf::bitmask_type> mask((rows+31)/32,0);
  std::vector<double> values(rows);
  int32_t nulls=0;
  for (int32_t row=0;row<rows;++row) {
    values[row]=1.25+row;
    if (row%3!=1) {
      mask[row/32]|=uint32_t{1}<<(row%32);
      runtime(cudaMemcpyAsync(column->mutable_view().data<double>()+row,&values[row],sizeof(double),
                              cudaMemcpyHostToDevice,stream.get()));
    } else if (row>=offset) ++nulls;
  }
  // Deliberately leave NULL data and unused allocation padding unwritten.
  runtime(cudaMemcpyAsync(column->mutable_view().null_mask(),mask.data(),
      mask.size()*sizeof(::cudf::bitmask_type),cudaMemcpyHostToDevice,stream.get()));
  stream.sync();
  ::cudf::column_view view(column->type(),count,column->view().data<double>(),
                         column->view().null_mask(),nulls,offset);
  auto exported=::cudf::to_arrow_host(view,stream,mr);
  const auto& array=exported->array;
  check(array.length==count && array.null_count==nulls && array.offset==0,"Arrow host slice facts");
  const auto* valid=static_cast<const uint8_t*>(array.buffers[0]);
  const auto* data=static_cast<const double*>(array.buffers[1]);
  for (int32_t row=0;row<count;++row) {
    const bool wanted=(row+offset)%3!=1;
    check((!valid || bool((valid[row/8]>>(row%8))&1))==wanted,"Arrow host export validity");
    check(data[row]==(wanted ? values[row+offset] : 0.),"Arrow host export initialized payload");
  }
}
} // namespace
int main() {
  try {
    check(::cudf::config_default_pinned_memory_resource({size_t{0}}),"fixture pinned resource");
    rmm::cuda_stream stream;
    rmm::mr::cuda_memory_resource resource;
    size_t cases=0;
    for (int64_t rows:{1,9,31,32,33,511,512,513}) for (int64_t offset=0;offset<8;++offset)
      for (bool unknown:{false,true}) {
        import(rows,offset,unknown,::cuda::stream_ref{stream},resource); ++cases;
      }
    for (int32_t rows:{1,33,65}) for (int32_t offset:{0,5}) {
      exportNullable(rows,offset,::cuda::stream_ref{stream},resource);
    }
    std::vector<std::future<void>> concurrent;
    for (int worker=0;worker<4;++worker) concurrent.push_back(std::async(std::launch::async,[worker] {
      runtime(cudaSetDevice(0)); runtime(cudaFree(nullptr));
      rmm::cuda_stream producer;
      rmm::mr::cuda_memory_resource owned;
      for (int iteration=0;iteration<16;++iteration) {
        import(33,(worker+iteration)%8,true,::cuda::stream_ref{producer},owned);
        copyNullableStrings(::cuda::stream_ref{producer},owned);
      }
    }));
    for (auto& work:concurrent) work.get();
    std::cout<<"Arrow boolean/validity independent slices="<<cases<<": PASS\n";
  } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
