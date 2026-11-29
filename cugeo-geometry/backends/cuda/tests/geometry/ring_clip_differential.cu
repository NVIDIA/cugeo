// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The ring clip (segments/ring_clip.cuh) on generated and hand-built
// corpora (ring_corpus.hpp, ring_corpus_edges.hpp):
// - paths: the one-thread clip (clip_ring, counted, then written) and the
//   batch (clip_count, clip_write) at several piece sizes, skipping and
//   not, give the same point counts and bytes;
// - contract: every item's clipped ring satisfies the host model of the
//   contract (ring_clip_model.hpp), and the model rejects mutated rings
//   (start rotated past a piece, reversed, a vertex off C's sides, a
//   crossing moved along its side, a corner of a winding ring dropped);
//   the run fails when it compared nothing or a mutation found no ring;
// - ring facts and copy_distinct against per-ring folds.
// Modes: `small` (the sanitizer entries), `sample` (every merge), none
// (nightly: larger corpora).

#include "region_union_harness.hpp"
#include "ring_clip_model.hpp"
#include "ring_corpus.hpp"
#include "ring_corpus_edges.hpp"
#include "src/device/segments/primitives.cuh"
#include "src/device/segments/ring_clip.cuh"
#include "src/device/segments/ring_facts.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>

namespace {

using namespace ring_corpus;
using union_harness::TestWorkspace;
using buffer_fixture::DeviceArray;
using buffer_fixture::checked;
using buffer_fixture::expect;
namespace planar = cugeo_geometry_cuda::geometry::planar;
namespace model = ring_clip_model;

// A ring's stored points as planar points, for the facts reference.
struct RingPoints {
    const double* coordinates;
    uint64_t begin;
    __device__ planar::Point operator[](uint64_t i) const {
        return {coordinates[4 * (begin + i)], coordinates[4 * (begin + i) + 1]};
    }
};

struct DeviceColumn {
    DeviceArray<double> coordinates;
    DeviceArray<uint64_t> ring_vertices;
    uint64_t rings = 0;
    explicit DeviceColumn(const Column& c)
        : coordinates(c.coordinates), ring_vertices(c.ring_vertices), rings(c.rings()) {}
    seg::RingColumn view() const { return {coordinates.data, ring_vertices.data, rings, 4}; }
};

// Per ring: the box folded from `identity` in stored order, its
// orientation (4+ points) and the points unequal to the last kept one (with them written
// when out is set).
__global__ void reference_facts_kernel(const double* xy, const uint64_t* rv, uint64_t rings,
                                       const uint8_t* wanted, seg::Box identity, seg::Box* box,
                                       uint8_t* ccw, uint64_t* distinct, const uint64_t* out,
                                       double* out_xy) {
    for (uint64_t r = cugeo_geometry_cuda::segments::thread_index(); r < rings;
         r += cugeo_geometry_cuda::segments::thread_count()) {
        const uint64_t b = rv[r], n = rv[r + 1] - b;
        seg::Box f = identity;
        uint8_t c = 0;
        uint64_t kept = 0;
        if (wanted == nullptr || wanted[r]) {
            planar::Point last{};
            for (uint64_t i = 0; i < n; ++i) {
                const planar::Point p{xy[4 * (b + i)], xy[4 * (b + i) + 1]};
                f = {fmin(f.min_x, p.x), fmin(f.min_y, p.y), fmax(f.max_x, p.x),
                     fmax(f.max_y, p.y)};
                if (kept && planar::same(p, last)) continue;
                if (out) {
                    out_xy[2 * (out[r] + kept)] = p.x;
                    out_xy[2 * (out[r] + kept) + 1] = p.y;
                }
                last = p;
                ++kept;
            }
            c = n >= 4 && planar::counterclockwise(RingPoints{xy, b}, n);
        }
        if (out) continue;
        box[r] = f;
        ccw[r] = c;
        distinct[r] = kept;
    }
}

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

template <class T>
std::vector<T> host(const T* device, uint64_t n) {
    std::vector<T> out(n);
    if (n) checked(cudaMemcpy(out.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
    return out;
}

// ring_chunks, the chunk total's download, then ring_chunk_facts.
void ring_facts(const seg::RingColumn& column, const uint8_t* wanted, const seg::Box& identity,
                seg::RingFacts& facts, TestWorkspace& ws, uint64_t* launches,
                seg::Extent extent = seg::Extent::kAll) {
    checked(cudaError_t(seg::ring_chunks(column, wanted, facts, ws, launches)), "ring_chunks");
    if (facts.rings) ws.download(&facts.chunks, facts.ring_chunks + facts.rings, sizeof(uint64_t));
    checked(cudaError_t(seg::ring_chunk_facts(column, identity, facts, ws, launches, extent)),
            "ring_chunk_facts");
}

struct Columns {
    seg::RingColumn column[2];
};

struct StoredRing {
    seg::RingView view;
    uint64_t begin;
    __device__ planar::Point operator[](uint64_t i) const { return view.point(begin + i); }
};

struct Discard {
    __device__ void operator()(planar::Point) const {}
};
struct Put {
    double* xy;
    uint64_t at;
    __device__ void operator()(planar::Point p) {
        xy[2 * at] = p.x;
        xy[2 * at + 1] = p.y;
        ++at;
    }
};

// The one-thread clip of each item, a thread an item: its point count
// (at null), else its points at xy + 2 * at[i].
__global__ void one_thread_kernel(Columns in, const seg::ClipItem* items, const seg::Box* boxes,
                                  uint64_t count, const uint64_t* at, uint64_t* points,
                                  double* xy) {
    for (uint64_t i = cugeo_geometry_cuda::segments::thread_index(); i < count;
         i += cugeo_geometry_cuda::segments::thread_count()) {
        const seg::ClipItem item = items[i];
        const seg::RingView view = seg::view_of(in.column[item.column]);
        const uint64_t begin = view.begin(item.ring), n = view.end(item.ring) - begin;
        const StoredRing ring{view, begin};
        if (at == nullptr) {
            Discard none;
            points[i] = seg::clip_ring(ring, n, boxes[item.box], none);
        } else if (at[i + 1] > at[i]) {
            Put put{xy, at[i]};
            seg::clip_ring(ring, n, boxes[item.box], put);
        }
    }
}

// An item's clipped ring: points at[i] .. at[i + 1] of xy.
struct Clipped {
    std::vector<uint64_t> at;
    std::vector<double> xy;
};

uint64_t first_count_difference(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    for (size_t i = 1; i < std::min(a.size(), b.size()); ++i)
        if (a[i] - a[i - 1] != b[i] - b[i - 1]) return i - 1;
    return 0;
}
uint64_t first_point_difference(const Clipped& a, const Clipped& b) {
    for (size_t i = 0; i + 1 < a.at.size(); ++i)
        if (std::memcmp(a.xy.data() + 2 * a.at[i], b.xy.data() + 2 * a.at[i],
                        (a.at[i + 1] - a.at[i]) * 16) != 0)
            return i;
    return 0;
}

std::vector<model::Point> points_of(const Ring& r) {
    std::vector<model::Point> out;
    for (const P& p : r) out.push_back({p.x, p.y});
    return out;
}

// Mutations of a clipped ring Q (closed, k >= 3) the model must reject;
// each returns false when Q has no place for it.
enum Mutation { kRotated, kReversed, kOffSide, kMoved, kDroppedCorner, kZeroSign, kMutations };
const char* const kMutationNames[] = {"start rotated past a piece", "reversed",
                                      "vertex off the sides", "crossing moved",
                                      "corner dropped", "stored zero's sign flipped"};

std::vector<model::Point> closed_from(const std::vector<model::Point>& q, uint64_t start) {
    const uint64_t k = q.size() - 1;
    std::vector<model::Point> out;
    for (uint64_t t = 0; t < k; ++t) out.push_back(q[(start + t) % k]);
    out.push_back(out.front());
    return out;
}

bool corner(const seg::Box& c, model::Point v) {
    return (v.x == c.min_x || v.x == c.max_x) && (v.y == c.min_y || v.y == c.max_y);
}

bool mutate(int kind, const std::vector<model::Point>& q, const seg::Box& c,
            const std::vector<model::Point>& stored, const model::Found& found,
            std::vector<model::Point>& out) {
    const uint64_t k = q.size();
    auto stored_point = [&](model::Point v) {
        for (const auto& p : stored)
            if (model::same(p, v)) return true;
        return false;
    };
    switch (kind) {
        case kRotated: {
            // Past the first piece, when a later piece is of a later segment.
            int64_t first = -1;
            uint64_t end = 0;
            bool later = false;
            for (uint64_t t = 0; t < found.edge.size(); ++t) {
                if (found.edge[t] < 0) continue;
                if (first < 0) {
                    first = found.edge[t];
                    end = t + 1;
                } else if (found.edge[t] > first) {
                    later = true;
                }
            }
            if (!later) return false;
            out = closed_from(q, end);
            return true;
        }
        case kReversed: {
            if (!found.winds) return false;
            out.assign(q.rbegin(), q.rend());
            return true;
        }
        case kOffSide: {
            // A point between q0 and q1, a hundredth of C inside both.
            const double w = c.max_x - c.min_x, h = c.max_y - c.min_y;
            if (!std::isfinite(w) || !std::isfinite(h)) return false;
            const model::Point m{std::clamp((q[0].x + q[1].x) / 2, c.min_x + w / 100, c.max_x - w / 100),
                                 std::clamp((q[0].y + q[1].y) / 2, c.min_y + h / 100, c.max_y - h / 100)};
            out = q;
            out.insert(out.begin() + 1, m);
            return true;
        }
        case kMoved: {
            // A crossing on a side, not a corner or a stored point, at the end
            // of a piece, moved along its side by a thousandth of the side.
            for (uint64_t t = 1; t + 1 < k; ++t) {
                const model::Point v = q[t];
                const bool x_side = v.x == c.min_x || v.x == c.max_x;
                const bool y_side = v.y == c.min_y || v.y == c.max_y;
                if (x_side == y_side || stored_point(v)) continue;
                if (found.edge[t - 1] < 0 && found.edge[t] < 0) continue;
                const double lo = x_side ? c.min_y : c.min_x, hi = x_side ? c.max_y : c.max_x;
                if (!std::isfinite(hi - lo)) continue;
                out = q;
                double& u = x_side ? out[t].y : out[t].x;
                u = u < (lo + hi) / 2 ? u + (hi - lo) / 1000 : u - (hi - lo) / 1000;
                if (model::same(out[t], out[t - 1]) || model::same(out[t], out[t + 1])) continue;
                return true;
            }
            return false;
        }
        case kZeroSign: {
            // A zero ordinate's sign of a stored point reached from another
            // in C, not q0 or the closing point (no merge applies).
            auto in_c = [&](model::Point v) {
                return c.min_x <= v.x && v.x <= c.max_x && c.min_y <= v.y && v.y <= c.max_y;
            };
            for (uint64_t j = 1; j + 1 < stored.size(); ++j) {
                const model::Point v = stored[j], before = stored[j - 1];
                if ((v.x != 0 && v.y != 0) || !in_c(v) || !in_c(before) || model::same(v, before))
                    continue;
                model::Point flipped = v;
                (v.x == 0 ? flipped.x : flipped.y) = -(v.x == 0 ? v.x : v.y);
                bool taken = false;
                for (const auto& p : stored) taken = taken || model::identical(p, flipped);
                if (taken) continue;
                for (uint64_t t = 1; t + 1 < k; ++t)
                    if (model::identical(q[t], v)) {
                        out = q;
                        out[t] = flipped;
                        return true;
                    }
            }
            return false;
        }
        default: {
            // Of a ring that runs along C's sides only.
            if (!found.winds) return false;
            for (int64_t e : found.edge)
                if (e >= 0) return false;
            for (uint64_t t = 1; t + 1 < k; ++t)
                if (corner(c, q[t]) && found.edge[t - 1] < 0 && found.edge[t] < 0 &&
                    !model::same(q[t - 1], q[t + 1])) {
                    out = q;
                    out.erase(out.begin() + t);
                    return true;
                }
            return false;
        }
    }
}

// Model checks and mutations over the run.
uint64_t g_modelled = 0, g_full = 0;
uint64_t g_mutated[kMutations] = {};
constexpr uint64_t kMutationsPerCorpus = 20;

struct Stats {
    uint64_t items = 0, points = 0, clipped = 0, dropped = 0;
};

// Rings, items and output points compared over the run.
uint64_t g_compared = 0;

class Check {
  public:
    explicit Check(const Corpus& corpus)
        : corpus_(corpus), a_(corpus.column[0]), b_(corpus.column[1]), boxes_(corpus.boxes),
          items_(corpus.items) {}
    ~Check() {
        if (facts_ready_) {
            seg::release(facts_[0], ws_);
            seg::release(facts_[1], ws_);
        }
    }

    // ring_facts and copy_distinct of both columns against the per-ring folds.
    void facts(bool half) {
        for (int c = 0; c < 2; ++c) {
            const DeviceColumn& column = c ? b_ : a_;
            std::vector<uint8_t> mask(column.rings, 1);
            if (half)
                for (uint64_t r = 0; r < column.rings; ++r) mask[r] = (r * 7 + c) % 3 != 0;
            DeviceArray<uint8_t> wanted(mask);
            for (int nan_identity = 0; nan_identity < 2; ++nan_identity) {
                const seg::Box identity = nan_identity ? seg::Box{NAN, NAN, NAN, NAN}
                                                       : seg::empty_box();
                const uint8_t* w = half ? wanted.data : nullptr;
                compare_facts(column, w, identity, mask);
            }
        }
    }


    // The one-thread clip of every item, the batch's at each piece size and
    // skip setting, the same bytes; each item's Q against the model, and
    // mutated Qs rejected by it.
    Stats clip(const std::vector<uint64_t>& pieces, bool time) {
        const Clipped one = one_thread(time);
        for (uint64_t piece : pieces)
            for (int skip = 1; skip >= 0; --skip) {
                const Clipped got = batch(piece, skip, time && piece == 0 && skip);
                const std::string how = " (piece " + std::to_string(piece) +
                                        (skip ? ", skipping)" : ", no skipping)");
                if (got.at != one.at)
                    fail_item(first_count_difference(got.at, one.at),
                              "batch point count differs from the one-thread clip's" + how);
                if (!same_bytes(got.xy, one.xy))
                    fail_item(first_point_difference(got, one),
                              "batch points differ from the one-thread clip's" + how);
                g_compared += corpus_.items.size() + got.xy.size() / 2;
            }
        return model(one);
    }

    [[noreturn]] void fail_item(uint64_t j, const std::string& what) const {
        const auto& item = corpus_.items[j];
        const auto& box = corpus_.boxes[item.box];
        const Ring ring = corpus_.column[item.column].ring(item.ring);
        std::string m = corpus_.name + ": item " + std::to_string(j) + " (" +
                        std::to_string(ring.size()) + " points): " + what + "; box";
        char buf[160];
        std::snprintf(buf, sizeof buf, " %a %a %a %a", box.min_x, box.min_y, box.max_x, box.max_y);
        m += buf;
        buffer_fixture::fail(m);
    }

    void compare_facts(const DeviceColumn& column, const uint8_t* wanted,
                       const seg::Box& identity, const std::vector<uint8_t>& mask) {
        const uint64_t rings = column.rings;
        TestWorkspace ws;
        uint64_t launches = 0;
        seg::RingFacts f;
        ring_facts(column.view(), wanted, identity, f, ws, &launches);
        DeviceArray<seg::Box> box(rings);
        DeviceArray<uint8_t> ccw(rings);
        DeviceArray<uint64_t> distinct(rings);
        if (rings)
            reference_facts_kernel<<<cugeo_geometry_cuda::segments::grid(rings, 64), 64>>>(
                column.coordinates.data, column.ring_vertices.data, rings, wanted, identity,
                box.data, ccw.data, distinct.data, nullptr, nullptr);
        checked(cudaDeviceSynchronize(), "reference facts");
        expect(same_bytes(host(f.box, rings), box.host(rings)), corpus_.name + ": ring boxes differ");
        expect(same_bytes(host(f.ccw, rings), ccw.host(rings)), corpus_.name + ": orientation differs");
        const auto want_distinct = distinct.host(rings);
        expect(same_bytes(host(f.distinct, rings), want_distinct),
               corpus_.name + ": distinct points differ");
        // The boxes-only extent: the same boxes and peaks, and no
        // other fact (ring_facts.cuh, Extent::kBoxes).
        {
            seg::RingFacts b;
            ring_facts(column.view(), wanted, identity, b, ws, &launches, seg::Extent::kBoxes);
            expect(same_bytes(host(b.box, rings), box.host(rings)),
                   corpus_.name + ": boxes-only ring boxes differ");
            expect(same_bytes(host(b.peak, rings), host(f.peak, rings)),
                   corpus_.name + ": boxes-only peaks differ");
            expect(b.ccw == nullptr && b.distinct == nullptr && b.chunk_box == nullptr &&
                       b.chunk_nan == nullptr && b.chunk_distinct == nullptr &&
                       b.group_box == nullptr && b.group_nan == nullptr,
                   corpus_.name + ": boxes-only facts hold other facts");
            seg::release(b, ws);
        }
        // Unwanted rings have no chunks.
        const auto ring_chunks = host(f.ring_chunks, rings + 1);
        for (uint64_t r = 0; r < rings; ++r)
            if (!mask[r]) expect(ring_chunks[r + 1] == ring_chunks[r], "unwanted ring has chunks");
        // copy_distinct of every wanted ring, in reverse ring order.
        std::vector<seg::CopyItem> items;
        std::vector<uint64_t> out(rings, 0);
        uint64_t total = 0;
        for (uint64_t r = rings; r-- > 0;) {
            if (!mask[r]) continue;
            out[r] = total;
            items.push_back({r, total, 0, 0});
            total += want_distinct[r];
        }
        DeviceArray<seg::CopyItem> d_items(items);
        DeviceArray<uint64_t> d_out(out);
        DeviceArray<double> got(2 * total), want(2 * total);
        seg::ColumnPair pair{{column.view(), column.view()}, {f, f}};
        checked(cudaError_t(seg::copy_distinct(pair, d_items.data, items.size(), got.data, ws,
                                               &launches)),
                "copy_distinct");
        if (rings)
            reference_facts_kernel<<<cugeo_geometry_cuda::segments::grid(rings, 64), 64>>>(
                column.coordinates.data, column.ring_vertices.data, rings, wanted, identity,
                nullptr, nullptr, nullptr, d_out.data, want.data);
        checked(cudaDeviceSynchronize(), "copies");
        expect(same_bytes(got.host(), want.host()), corpus_.name + ": copied rings differ");
        g_compared += rings + total;
        seg::release(f, ws);
        checked(cudaDeviceSynchronize(), "release");
    }

    Clipped one_thread(bool time) {
        const uint64_t count = corpus_.items.size();
        const Columns in{{a_.view(), b_.view()}};
        DeviceArray<uint64_t> at(count + 1);
        checked(cudaMemset(at.data, 0, (count + 1) * sizeof(uint64_t)), "zero");
        const auto start = std::chrono::steady_clock::now();
        one_thread_kernel<<<cugeo_geometry_cuda::segments::grid(count), cugeo_geometry_cuda::segments::kThreads>>>(
            in, items_.data, boxes_.data, count, nullptr, at.data, nullptr);
        checked(cudaGetLastError(), "one-thread count");
        uint64_t total = 0;
        checked(cudaError_t(seg::exclusive_sum(at.data, count + 1, ws_, total)), "scan");
        DeviceArray<double> xy(2 * total);
        one_thread_kernel<<<cugeo_geometry_cuda::segments::grid(count), cugeo_geometry_cuda::segments::kThreads>>>(
            in, items_.data, boxes_.data, count, at.data, nullptr, xy.data);
        checked(cudaDeviceSynchronize(), "one-thread write");
        if (time)
            std::printf("  %s: one-thread clip %.3f ms\n", corpus_.name.c_str(),
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        return {at.host(count + 1), xy.host(2 * total)};
    }

    Clipped batch(uint64_t piece, bool skip, bool time) {
        if (!facts_ready_) {
            uint64_t launches = 0;
            ring_facts(a_.view(), nullptr, seg::empty_box(), facts_[0], ws_, &launches);
            ring_facts(b_.view(), nullptr, seg::empty_box(), facts_[1], ws_, &launches);
            facts_ready_ = true;
        }
        const uint64_t count = corpus_.items.size();
        std::vector<uint64_t> first(count + 1, 0);
        for (uint64_t i = 0; i < count; ++i) {
            const auto& item = corpus_.items[i];
            const auto& rv = corpus_.column[item.column].ring_vertices;
            const uint64_t n = rv[item.ring + 1] - rv[item.ring];
            first[i + 1] = first[i] + (n >= 2 ? n - 1 : 0);
        }
        DeviceArray<uint64_t> d_first(first);
        const seg::ColumnPair pair{{a_.view(), b_.view()}, {facts_[0], facts_[1]}};
        const seg::ClipBatch in{pair, items_.data, d_first.data, count, first[count], boxes_.data,
                                piece, skip};
        DeviceArray<uint64_t> at(count + 1);
        checked(cudaMemset(at.data, 0, (count + 1) * sizeof(uint64_t)), "zero");
        uint64_t launches = 0;
        const auto start = std::chrono::steady_clock::now();
        seg::ClipPieces pieces;
        checked(cudaError_t(seg::clip_count(in, at.data, pieces, ws_, &launches)), "clip_count");
        uint64_t total = 0;
        checked(cudaError_t(seg::exclusive_sum(at.data, count + 1, ws_, total)), "scan");
        DeviceArray<double> xy(2 * total);
        checked(cudaError_t(seg::clip_write(in, pieces, at.data, xy.data, ws_, &launches)),
                "clip_write");
        const seg::ClipPieces used = pieces;
        seg::release(pieces, ws_);
        checked(cudaDeviceSynchronize(), "batch");
        if (time)
            std::printf("  %s: batch clip %.3f ms (%llu pieces of %llu segments, %llu launches)\n",
                        corpus_.name.c_str(),
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(),
                        (unsigned long long)used.pieces, (unsigned long long)used.piece,
                        (unsigned long long)launches);
        return {at.host(count + 1), xy.host(2 * total)};
    }

    Stats model(const Clipped& got) {
        Stats s;
        uint64_t mutated[kMutations] = {};
        for (uint64_t i = 0; i < corpus_.items.size(); ++i) {
            const auto& item = corpus_.items[i];
            const auto& b = corpus_.boxes[item.box];
            const std::vector<model::Point> stored =
                points_of(corpus_.column[item.column].ring(item.ring));
            std::vector<model::Point> q;
            for (uint64_t t = got.at[i]; t < got.at[i + 1]; ++t)
                q.push_back({got.xy[2 * t], got.xy[2 * t + 1]});
            const model::Box c{b.min_x, b.min_y, b.max_x, b.max_y};
            model::Found found;
            if (const std::string e = model::check(stored, c, q, &found); !e.empty()) {
                for (const auto& p : stored) std::fprintf(stderr, "  P %a %a\n", p.x, p.y);
                for (const auto& p : q) std::fprintf(stderr, "  Q %a %a\n", p.x, p.y);
                fail_item(i, "clipped ring breaks the contract: " + e);
            }
            ++g_modelled;
            g_full += found.full;
            ++s.items;
            s.points += q.size();
            (q.empty() ? s.dropped : s.clipped) += 1;
            if (q.empty() || !found.full) continue;
            for (int kind = 0; kind < kMutations; ++kind) {
                if (mutated[kind] >= kMutationsPerCorpus) continue;
                std::vector<model::Point> bad;
                if (!mutate(kind, q, b, stored, found, bad)) continue;
                if (model::check(stored, c, bad).empty())
                    fail_item(i, std::string("the model accepts a clipped ring mutated: ") +
                                     kMutationNames[kind]);
                ++mutated[kind];
                ++g_mutated[kind];
            }
        }
        return s;
    }

    const Corpus& corpus_;
    DeviceColumn a_, b_;
    DeviceArray<seg::Box> boxes_;
    DeviceArray<seg::ClipItem> items_;
    TestWorkspace ws_;
    seg::RingFacts facts_[2];
    bool facts_ready_ = false;
};

void run(const Corpus& corpus, bool facts, bool time, const std::vector<uint64_t>& pieces) {
    Check check(corpus);
    if (facts) {
        check.facts(false);
        check.facts(true);
    }
    const Stats s = check.clip(pieces, time);
    std::printf("ok %s: %llu items (%llu clipped, %llu dropped), %llu output points\n",
                corpus.name.c_str(), (unsigned long long)s.items, (unsigned long long)s.clipped,
                (unsigned long long)s.dropped, (unsigned long long)s.points);
}

// The model takes the clip of each ring and rejects it with the stored -0
// at `at` written as +0, which no merge permits: a ring returning into C
// from outside at a stored -0 below the point it left C through, and one
// that leaves C at (0, 1), returns to a repeat of a stored point in C and
// then reaches a stored (-0, 1).
void model_cases() {
    struct Case {
        std::vector<model::Point> stored, clip;
        uint64_t at;
    };
    const model::Box c{0, -2, 2, 2};
    const std::vector<Case> cases = {
        {{{0, 1}, {0, 3}, {-0.0, 1.5}, {1, 1}, {0, 1}},
         {{0, 1}, {0, 2}, {-0.0, 1.5}, {1, 1}, {0, 1}},
         2},
        {{{1, 1}, {-1, 1}, {1, 1}, {-0.0, 1}, {1, 0}, {1, 1}},
         {{1, 1}, {0, 1}, {1, 1}, {-0.0, 1}, {1, 0}, {1, 1}},
         3}};
    for (const Case& k : cases) {
        const std::string e = model::check(k.stored, c, k.clip);
        expect(e.empty(), "model rejects a clip: " + e);
        std::vector<model::Point> bad = k.clip;
        bad[k.at].x = 0.0;
        expect(!model::check(k.stored, c, bad).empty(),
               "model accepts a stored -0 written as +0 that no merge permits");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (!mode.empty() && mode != "small" && mode != "sample") {
        std::cerr << "usage: " << argv[0] << " [small|sample]\n";
        return 2;
    }
    try {
        const bool small = mode == "small", sample = mode == "sample", full = mode.empty();
        model_cases();
        const std::vector<uint64_t> pieces = small ? std::vector<uint64_t>{0, 32, 100}
                                                   : std::vector<uint64_t>{0, 32, 33, 100, 1024};
        run(edge_cases(1, !full), true, false, pieces);
        run(group_runs(5), true, false, pieces);
        for (uint64_t seed = 2; seed < (full ? 10u : 4u); ++seed)
            run(mixed(seed, small ? 150 : 600), true, false, pieces);
        for (uint64_t seed = 3; seed < (full ? 6u : 4u); ++seed)
            run(origin_runs(seed, small ? 60 : 300), true, false, pieces);
        run(ring_corpus::small(4, small ? 2000 : (full ? 200000 : 20000)), !full, !small, pieces);
        if (!small) run(huge(6, full ? 200000 : 20000, full ? 2000 : 200), true, true, pieces);
        if (full) run(long_batch(10), false, true, {0, 1024});
        for (int kind = 0; kind < kMutations; ++kind)
            expect(g_mutated[kind] > 0,
                   std::string("no clipped ring took the mutation: ") + kMutationNames[kind]);
        expect(g_modelled > 0 && g_full > 0 && g_compared > 0, "compared nothing");
        std::printf("ring clip differential: %llu items against the model (%llu with every "
                    "check), %llu comparisons; mutations rejected:",
                    (unsigned long long)g_modelled, (unsigned long long)g_full,
                    (unsigned long long)g_compared);
        for (int kind = 0; kind < kMutations; ++kind)
            std::printf(" %s %llu%s", kMutationNames[kind], (unsigned long long)g_mutated[kind],
                        kind + 1 < kMutations ? "," : "\n");
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
