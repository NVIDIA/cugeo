// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <type_traits>

// CUGEO_RELATE_TRACE=1 enables flushed stderr records around this single-threaded probe's host calls.
// BEGIN precedes the call; END means host return, not success or GPU completion. Exceptions leave
// BEGIN unmatched. IDs and steady-clock seconds are local to this process; names are literal tokens.
namespace coverage_study_trace {
inline double seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline uint64_t next_id() { static uint64_t value=0; return ++value; }
inline void record(const char* event,uint64_t id,const char* phase,const char* call,double begin) {
    const auto now=seconds();
    std::fprintf(stderr,"{\"event\":\"%s\",\"id\":%llu,\"phase\":\"%s\",\"call\":\"%s\","
                        "\"monotonic_s\":%.9f,\"elapsed_s\":%.9f}\n",
                 event,static_cast<unsigned long long>(id),phase,call,now,now-begin);
    std::fflush(stderr);
}
template<class F> auto call(const char* phase,const char* name,F&& operation) {
    const auto* setting=std::getenv("CUGEO_RELATE_TRACE");
    const bool enabled=setting && std::strcmp(setting,"1")==0;
    if (!enabled) return operation();
    const auto id=next_id();
    const auto begin=seconds();
    record("native_begin",id,phase,name,begin);
    if constexpr (std::is_void_v<decltype(operation())>) {
        operation();
        record("native_end",id,phase,name,begin);
    } else {
        auto result=operation();
        record("native_end",id,phase,name,begin);
        return result;
    }
}
}

#define STUDY_CALL(phase,function,...) \
    coverage_study_trace::call(phase,#function,[&] { return function(__VA_ARGS__); })
