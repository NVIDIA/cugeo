// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: matched rectangle/point fixtures, exact counts and explicit timing output.
// Does not own: admission, spatial computation, resources or measured execution.
#pragma once
#include <cugeo/geometry/velox/contracts/join.h>
#include <velox/vector/ComplexVector.h>
#include <velox/vector/FlatVector.h>
#include <charconv>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>
namespace cugeo::geometry::velox::benchmark {
using namespace facebook::velox;
using Counts=std::vector<std::pair<int64_t,int64_t>>;
struct Config {
  uint64_t rows=7, repetitions=5, batch=7, page=4096;
  bool emit=true;
  static Config parse(int argc,char** argv) {
    VELOX_USER_CHECK(argc==6,"usage: --benchmark ROWS REPETITIONS BATCH_ROWS PAGE_ROWS");
    Config result;
    uint64_t* values[]{&result.rows,&result.repetitions,&result.batch,&result.page};
    for (size_t i=0;i<4;++i) {
      const std::string text=argv[i+2];
      auto [end,error]=std::from_chars(text.data(),text.data()+text.size(),*values[i]);
      VELOX_USER_CHECK(error==std::errc{} && end==text.data()+text.size(),"invalid benchmark integer");
    }
    VELOX_USER_CHECK(result.rows<=1000000 && result.repetitions>0 && result.repetitions<=1000 &&
        result.batch>0 && result.batch<=65536 && result.page>0 && result.page<=65536,
        "resource limit: benchmark fixture/configuration extent");
    return result;
  }
};
inline void word(std::string& out,uint32_t value) {
  for (unsigned i=0;i<4;++i) out.push_back((value>>(8*i))&255);
}
inline void real(std::string& out,double value) {
  uint64_t bits;std::memcpy(&bits,&value,8);
  for (unsigned i=0;i<8;++i) out.push_back((bits>>(8*i))&255);
}
inline std::string point(double x) {
  std::string out(1,'\1');word(out,1);real(out,x);real(out,1.);return out;
}
inline std::string rectangle(double low) {
  std::string out(1,'\1');word(out,3);word(out,1);word(out,5);
  for (auto [x,y]:{std::pair{low,0.},{low+4,0.},{low+4,4.},{low,4.},{low,0.}}) {
    real(out,x);real(out,y);
  }
  return out;
}
inline int64_t pointId(uint64_t row) {return 9007199254740993LL+row;}
inline RowVectorPtr rows(memory::MemoryPool* pool,uint64_t begin,uint64_t end,bool regions=false) {
  auto type=ROW({"key","shape"},{BIGINT(),VARBINARY()});
  auto output=BaseVector::create<RowVector>(type,end-begin,pool);
  constexpr double xs[]{1,3,5,9,3,0,0};
  for (uint64_t row=begin;row<end;++row) {
    const auto i=row-begin;
    output->childAt(0)->as<FlatVector<int64_t>>()->set(i,regions ? row+1 : pointId(row));
    auto bytes=regions ? rectangle(row*2.) : point(xs[row%7]);
    output->childAt(1)->as<FlatVector<StringView>>()->set(i,StringView(bytes));
    output->childAt(1)->setNull(i,!regions && row%7==6);
  }
  return output;
}
inline Counts expected(uint64_t count) {
  Counts result;
  for (int64_t region:{1,2}) {
    uint64_t matches=(count/7)*3;
    for (uint64_t row=0;row<count%7;++row)
      matches+=region==1 ? row==0 || row==1 || row==4 : row==1 || row==2 || row==4;
    if (matches) result.emplace_back(region,matches);
  }
  return result;
}
inline Counts expectedPairs(uint64_t count) {
  VELOX_USER_CHECK_LE(count,64,"resource limit: analytic pair fixture is bounded to 64 rows");
  constexpr int64_t xs[]{1,3,5,9,3,0,0};
  Counts result;
  for (uint64_t row=0;row<count;++row) {
    if (row%7==6) continue;
    for (int64_t region:{1,2}) {
      const auto low=(region-1)*2;
      if (low<xs[row%7] && xs[row%7]<low+4) result.emplace_back(pointId(row),region);
    }
  }
  return result;
}
inline void collect(const RowVectorPtr& batch,Counts& counts) {
  VELOX_CHECK(batch && batch->typeKind()==TypeKind::ROW,"benchmark requires a row result");
  VELOX_CHECK_EQ(batch->childrenSize(),2,"benchmark requires two Int64 columns");
  const auto& left=batch->childAt(0); const auto& right=batch->childAt(1);
  VELOX_CHECK(left && right && left->typeKind()==TypeKind::BIGINT && right->typeKind()==TypeKind::BIGINT,
      "benchmark result types must be Int64");
  auto l=left->as<FlatVector<int64_t>>(); auto r=right->as<FlatVector<int64_t>>();
  VELOX_CHECK(l && r,"benchmark requires owned flat Int64 result columns");
  VELOX_CHECK_EQ(left->size(),batch->size()); VELOX_CHECK_EQ(right->size(),batch->size());
  for (vector_size_t i=0;i<batch->size();++i) {
    VELOX_CHECK(!batch->isNullAt(i) && !left->isNullAt(i) && !right->isNullAt(i),
        "benchmark result row and cells must not be NULL");
    counts.emplace_back(l->valueAt(i),r->valueAt(i));
  }
}
inline uint64_t elapsed(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
}
inline void report(const char* lane,const Config& config,uint64_t iteration,
    uint64_t planNs,uint64_t queryNs,uint64_t preparations,uint64_t probes,uint64_t pages,
    std::optional<uint64_t> sdkOwnedPeak,const cugeo::geometry::velox::JoinObservations* spatial=nullptr) {
  if (!config.emit) return;
  std::cout<<"{\"velox_benchmark\":1,\"lane\":\""<<lane<<"\",\"rows\":"<<config.rows
      <<",\"iteration\":"<<iteration<<",\"batch_rows\":"<<config.batch<<",\"page_rows\":"<<config.page
      <<",\"drivers\":1,\"source\":\"host_values\",\"plan_ns\":"<<planNs<<",\"query_ns\":"<<queryNs
      <<",\"process_first_query\":"<<(iteration==0 ? "true" : "false")
      <<",\"preparations\":"<<preparations<<",\"probe_batches\":"<<probes<<",\"pages\":"<<pages
      <<",\"sdk_owned_peak\":";
  if (sdkOwnedPeak) std::cout<<*sdkOwnedPeak;else std::cout<<"null";
  std::cout<<",\"prepared_state_reused_between_queries\":false";
  if (spatial) {
    std::cout<<",\"build_input_rows\":"<<spatial->buildInputRows.load();
  }
  std::cout<<"}\n";
}
} // namespace cugeo::geometry::velox::benchmark
