// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo_geometry_cuda_test_support/interposer.hpp"
#include <stdexcept>

namespace preparation_test {
enum class GroupingStrategy { Empty, Singleton, Dictionary, Increasing, Generic };
enum GroupingLaunch : unsigned {
    IncreasingLaunch = 1, DictionaryLaunch = 2, GenericLaunch = 4,
    SingletonLaunch = 8, GroupingNameError = 16
};
struct GroupingObservation {
    unsigned launches;
    bool increasing() const { return (launches & IncreasingLaunch) != 0; }
    GroupingStrategy strategy() const {
        const auto exclusive = launches & (IncreasingLaunch | GenericLaunch | SingletonLaunch);
        if ((launches & GroupingNameError) ||
            (exclusive && (exclusive & (exclusive - 1))) ||
            ((launches & DictionaryLaunch) && (exclusive & (IncreasingLaunch | SingletonLaunch))))
            throw std::runtime_error("unrecognized or overlapping preparation grouping strategies");
        if (launches & GenericLaunch) return GroupingStrategy::Generic;
        if (launches & IncreasingLaunch) return GroupingStrategy::Increasing;
        if (launches & DictionaryLaunch) return GroupingStrategy::Dictionary;
        if (launches & SingletonLaunch) return GroupingStrategy::Singleton;
        return GroupingStrategy::Empty;
    }
};
class GroupingTrace {
    using Begin = int (*)();
    using End = unsigned (*)();
    End end_;
public:
    GroupingTrace() : end_(cugeo::geometry::cuda::test_support::seam_symbol<End>(
        "preparation_grouping_trace_end", "preload cugeo_geometry_cuda_preparation_faults")) {
        const auto begin = cugeo::geometry::cuda::test_support::seam_symbol<Begin>(
            "preparation_grouping_trace_begin", "preload cugeo_geometry_cuda_preparation_faults");
        if (begin()) throw std::runtime_error("nested preparation grouping trace");
    }
    GroupingObservation finish() {
        GroupingObservation result{end_()};
        end_ = nullptr;
        result.strategy();
        return result;
    }
    ~GroupingTrace() { if (end_) end_(); }
    GroupingTrace(const GroupingTrace&) = delete;
    GroupingTrace& operator=(const GroupingTrace&) = delete;
};
}
