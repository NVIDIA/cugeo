// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Order-key ranks and serialized bodies come from geometry_order_key_oracle.hpp.
// kDocumented covers Z/M prefixes where captured comparison is non-transitive;
// those rows follow the local contract instead.
#include "geometry_order_key_oracle.hpp"
#include "wkb_rows_fixture.hpp"

#include <algorithm>
#include <iostream>
#include <map>
#include <optional>

using namespace geoarrow_fixture;
using namespace wkb_rows;
namespace {
Rows rows_of(const order_key_oracle::Set& set) { return {set.name, set.srid, set.rows, set.wkb}; }

// The keys of rows [first, first + count) (nullopt for a NULL key).
std::vector<std::optional<Bytes>> keys(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g, uint32_t flags, uint64_t first,
                                       uint64_t count) {
    cugeo_geometry_cuda_cuda_geometry_export_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
    desc.effective_srids = nullptr; desc.effective_srids_bytes = 0;
    desc.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY; desc.flags = flags; desc.first_row = first; desc.row_count = count;
    ArrowSchema schema{}; ArrowDeviceArray array{};
    cugeo_geometry_cuda_geometry_export_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_export_info);
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_export_arrow_device(context, g, &desc, &schema, &array, &info, &stats, &d), d);
    const bool narrow = flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS;
    expect(std::string(schema.format) == (narrow ? "z" : "Z"), "order key format");
    expect(std::string(schema.name ? schema.name : "") == "order_key", "order key field name");
    expect(schema.metadata == nullptr, "order key carries no extension metadata");
    expect(stats.h2d_bytes == 0, "order key export copied through the host");
    const auto& a = array.array;
    expect(uint64_t(a.length) == count && a.n_buffers == 3 && a.offset == 0, "order key array shape");
    std::vector<int64_t> offsets(count + 1);
    if (narrow) {
        const auto o = download<int32_t>(a.buffers[1], count + 1);
        std::copy(o.begin(), o.end(), offsets.begin());
    } else {
        offsets = download<int64_t>(a.buffers[1], count + 1);
    }
    expect(offsets[0] == 0 && uint64_t(offsets[count]) == info.payload_bytes, "order key payload extent");
    const auto payload = download<uint8_t>(a.buffers[2], info.payload_bytes);
    std::vector<uint8_t> bits;
    if (a.buffers[0]) bits = download<uint8_t>(a.buffers[0], (count + 7) / 8);
    std::vector<std::optional<Bytes>> out;
    int64_t nulls = 0;
    for (uint64_t i = 0; i < count; ++i) {
        expect(offsets[i] <= offsets[i + 1], "order key offsets monotone");
        const bool valid = bits.empty() || ((bits[i / 8] >> (i % 8)) & 1);
        if (!valid) {
            expect(offsets[i] == offsets[i + 1], "NULL order key has bytes");
            ++nulls;
            out.emplace_back();
        } else {
            out.emplace_back(Bytes(payload.begin() + offsets[i], payload.begin() + offsets[i + 1]));
        }
    }
    expect(nulls == a.null_count && uint64_t(nulls) == info.null_count, "order key null count");
    schema.release(&schema);
    a.release(const_cast<ArrowArray*>(&a));
    return out;
}

std::string hex(const Bytes& v) {
    static const char* digits = "0123456789abcdef"; std::string s;
    for (auto b : v) { s += digits[b >> 4]; s += digits[b & 15]; }
    return s;
}

void compare(const order_key_oracle::Set& set, const std::vector<std::optional<Bytes>>& got) {
    // Dense rank of each key under unsigned byte-wise order, a proper
    // prefix first (std::vector<uint8_t>'s lexicographic order).
    std::map<Bytes, int32_t> ranks;
    for (const auto& k : got) if (k) ranks.emplace(*k, 0);
    int32_t next = 0;
    for (auto& [key, rank] : ranks) rank = ++next;
    for (std::size_t i = 0; i < set.rows; ++i) {
        const int32_t rank = got[i] ? ranks.at(*got[i]) : -1;
        if (rank != set.rank[i])
            throw std::runtime_error(std::string(set.name) + ": row " + std::to_string(i) + " (" + set.wkb[i] +
                                     ") rank " + std::to_string(rank) + ", PostGIS " + std::to_string(set.rank[i]) +
                                     (got[i] ? "; key " + hex(*got[i]) : ""));
        if (got[i]) {
            const Bytes body(got[i]->begin() + std::min<std::size_t>(10, got[i]->size()), got[i]->end());
            if (hex(body) != set.body[i])
                throw std::runtime_error(std::string(set.name) + ": row " + std::to_string(i) + " (" + set.wkb[i] +
                                         ") body " + hex(body) + ", PostGIS " + set.body[i]);
        }
        if (got[i] && (*got[i])[0] != 1) {
            // EMPTY: class 0 and a zero hash.
            expect(std::all_of(got[i]->begin(), got[i]->begin() + 9, [](uint8_t b) { return b == 0; }),
                   std::string(set.name) + ": EMPTY key prefix");
        }
    }
}

std::vector<std::optional<Bytes>> ranked(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* g,
                                         const order_key_oracle::Set& set) {
    const auto wide = keys(context, g, 0, 0, set.rows);
    compare(set, wide);
    expect(keys(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS, 0, set.rows) == wide,
           std::string(set.name) + ": narrow offsets");
    const uint64_t first = set.rows / 3, count = set.rows - first - set.rows / 5;
    const auto range = keys(context, g, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS, first, count);
    expect(std::equal(range.begin(), range.end(), wide.begin() + first), std::string(set.name) + ": row range");
    expect(keys(context, g, 0, first, 0).empty(), std::string(set.name) + ": empty range");
    return wide;
}

// A set decoded, and filled with the decoded geometry's EMPTY members and
// keys; `members` says whether it must hold an EMPTY member.
void run(cugeo_geometry_cuda_context* context, const order_key_oracle::Set& set, uint64_t version, bool members) {
    cugeo_geometry_cuda_geometry* g = decode(context, rows_of(set), version);
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    check(cugeo_geometry_cuda_geometry_get_info(context, g, &info, &d), d);
    const auto decoded = ranked(context, g, set);
    cugeo_geometry_cuda_geometry_release(g);
    uint64_t ringless = 0;
    g = fill(context, rows_of(set), version + 8, &ringless);
    expect(info.empty_parts == ringless, std::string(set.name) + ": decoded empty_parts " +
                                             std::to_string(info.empty_parts) + ", the WKB holds " +
                                             std::to_string(ringless) + " EMPTY members");
    expect((ringless > 0) == members, std::string(set.name) + (members ? ": holds no EMPTY member"
                                                                        : ": holds an EMPTY member"));
    expect(ranked(context, g, set) == decoded, std::string(set.name) + ": filled keys differ from decoded keys");
    cugeo_geometry_cuda_geometry_release(g);
    std::cout << "  " << set.name << " (" << set.rows << " rows, " << ringless << " EMPTY members, SRID "
              << set.srid << ") PASS\n";
}
}  // namespace

int main() {
    try {
        cuda(cudaSetDevice(0));
        cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS; options.owned_device_bytes = 256ull << 20;
         options.host_output_bytes = 16ull << 20; options.output_rows = 4096;
        options.point_tile = 128; options.work_per_launch = 1024;
        cugeo_geometry_cuda_context* context = nullptr; cugeo_geometry_cuda_diagnostic d = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &d), d);
        uint64_t version = 900;
        for (const auto& set : order_key_oracle::kSets) run(context, set, version += 16, false);
        for (const auto& set : order_key_oracle::kEmptyMembers) run(context, set, version += 16, true);
        for (const auto& set : order_key_oracle::kDocumented) run(context, set, version += 16, false);
        cugeo_geometry_cuda_context_release(context);
        std::cout << "geometry order key PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
