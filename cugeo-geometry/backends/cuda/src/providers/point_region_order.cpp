// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: building the Point-group layout (device/point_region_order.h) of a
// prepared Point domain, over the whole domain or in row pages that fit.
// Does not own: the traversal that consumes the groups, or the group
// geometry itself (device/point_region_order.cu).
#include "point_region_order.hpp"

#include <algorithm>
#include <vector>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

std::unique_ptr<Buffer> optional_buffer(Context* c, uint64_t bytes) {
    try {
        return std::make_unique<Buffer>(c, bytes);
    } catch (const Failure& failure) {
        if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
        return nullptr;
    }
}

SortStorage sort_storage(Context* c, uint64_t rows) {
    SortStorage sort;
    submitted(cugeo_geometry_cuda_cpp_point_region_order_scratch(rows, &sort.scratch_bytes));
    Layout layout;
    const auto words = mul(add(rows, 1), 2 * sizeof(uint32_t));
    const auto keys = layout.slot(words);
    const auto entries = layout.slot(words);
    const auto groups = layout.slot(2 * sizeof(uint64_t));
    const auto scratch = layout.slot(sort.scratch_bytes);
    sort.storage = optional_buffer(c, layout.bytes);
    if (!sort.storage) return sort;
    sort.rows = rows;
    sort.keys = at<uint32_t>(*sort.storage, keys);
    sort.entries = at<uint32_t>(*sort.storage, entries);
    sort.groups = at<uint64_t>(*sort.storage, groups);
    sort.present = sort.groups + 1;
    sort.scratch = at<uint8_t>(*sort.storage, scratch);
    return sort;
}

cugeo_geometry_cuda::fragments::PointRegionGroups order_rows(
    Context* c, const cugeo_geometry_cuda_rt_points* points, const Prepared& prepared, uint64_t begin,
    uint64_t rows, uint64_t entry_base, uint32_t capacity,
    const SortStorage& sort, uint64_t* present, cugeo_geometry_cuda_stats* stats) {
    auto domain = prepared.domain;
    domain.point_begin = add(domain.point_begin, begin);
    domain.point_count = rows;
    cugeo_geometry_cuda::fragments::PointRegionGroups groups{};
    submitted(cugeo_geometry_cuda_cpp_point_region_order(
        points, &prepared.view, &domain, entry_base, capacity,
        sort.keys, sort.entries, sort.scratch, sort.scratch_bytes, sort.groups,
        present, &groups, c->stream));
    stats->kernel_launches += 4;
    stats->primitive_calls += 2;
    return groups;
}

}  // namespace

PointOrder build_point_order(Context* c, const cugeo_geometry_cuda_rt_points* points,
                             const Prepared& prepared, uint64_t lanes,
                             SortStorage& pages, cugeo_geometry_cuda_stats* stats,
                             std::initializer_list<const Buffer*> held) {
    PointOrder result;
    const auto pinned = [&](std::initializer_list<const Buffer*> own) {
        std::vector<const Buffer*> live(held);
        live.insert(live.end(), own);
        result.peak_pin_bytes =
            std::max(result.peak_pin_bytes,
                     pin_bytes(live.data(), live.data() + live.size()));
    };
    pinned({pages.storage.get()});
    const auto count = prepared.domain.point_count;
    const auto capacity = point_region_group_capacity(count, lanes);
    if (count <= capacity || count >= UINT32_MAX) return result;
    {
        auto whole = sort_storage(c, count);
        if (whole.storage) {
            pinned({whole.storage.get(), pages.storage.get()});
            result.storage = std::move(whole.storage);
            result.groups =
                order_rows(c, points, prepared, 0, count, 0, capacity,
                           whole, whole.present, stats);
            result.pages = 1;
            return result;
        }
    }

    Layout layout;
    const auto order = layout.slot(mul(count, sizeof(uint32_t)));
    const auto starts = layout.slot(mul(add(count, 1), sizeof(uint32_t)));
    const auto groups = layout.slot(sizeof(uint64_t));
    auto storage = optional_buffer(c, layout.bytes);
    if (!storage) {
        result.declined = true;
        return result;
    }
    if (!pages.storage) pages = point_order_page(c, count);
    pinned({storage.get(), pages.storage.get()});
    if (!pages.storage) {
        result.declined = true;
        return result;
    }
    const auto page_rows = pages.rows;
    auto* order_words = at<uint32_t>(*storage, order);
    auto* start_words = at<uint32_t>(*storage, starts);
    auto* group_count = at<uint64_t>(*storage, groups);
    static constexpr uint64_t zero = 0;
    upload(c, group_count, &zero, sizeof(zero));
    for (uint64_t begin = 0; begin < count; begin += page_rows) {
        const auto rows = std::min(page_rows, count - begin);
        const auto groups_of_page =
            order_rows(c, points, prepared, begin, rows, 0, capacity, pages,
                       nullptr, stats);
        submitted(cugeo_geometry_cuda_cpp_point_region_order_append(
            &groups_of_page, begin, rows, order_words, start_words,
            group_count, c->stream));
        stats->kernel_launches += 2;
        ++result.pages;
    }
    result.storage = std::move(storage);
    result.groups = {order_words, start_words, group_count, nullptr};
    return result;
}

SortStorage point_order_page(Context* c, uint64_t count) {
    const auto floor = std::min(kPointOrderMinimumPageRows, count / 2 + 1);
    auto page_rows = count / 2 + 1;
    SortStorage page;
    while (!(page = sort_storage(c, page_rows)).storage && page_rows > floor)
        page_rows = std::max(floor, page_rows / 2 + 1);
    return page;
}

cugeo_geometry_cuda::fragments::PointRegionGroups order_point_page(
    Context* c, const cugeo_geometry_cuda_rt_points* points, const Prepared& prepared, uint64_t begin,
    uint64_t rows, uint64_t lanes, const SortStorage& sort,
    cugeo_geometry_cuda_stats* stats) {
    require(rows <= sort.rows, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
            "Point order page exceeds its sort storage");
    return order_rows(c, points, prepared, begin, rows, begin,
                      point_region_group_capacity(rows, lanes), sort, nullptr,
                      stats);
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
