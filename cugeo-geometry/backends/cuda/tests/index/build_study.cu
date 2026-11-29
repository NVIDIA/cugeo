// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Construction and update study of the point quadtree against the prototype
// mechanisms of build_study_kernels.cuh. Run with the GPU to itself:
//   tools/gpu_run --exclusive --quiet -- timeout 1800 cugeo_geometry_cuda_index_build_study [--runs N] [--only text]
// --only matches "<section> <fixture>" (sections: build, update).
// --smoke: small adversarial fixtures with bounded paging, oracle checks
// only (ctest); --no-cursors skips every batch cursor query (the memcheck
// run, which covers the study's own kernels).
// --self-test: every checker rejects a corrupted result and an
// empty comparison, and accepts the uncorrupted one.
//
// Rows report median [min..max] ms over --runs reps after one warm-up, with
// the product and prototype alternated within each rep:
//  build   quadtree::build_async, then the same work in this harness with
//          FP64-loop or ordered-integer keys. Phases are stream
//          events; `wall` is host time from the first submission to the
//          stream synchronize after the last phase (for the product, after
//          its active-row count is read back). Build allocation is untimed
//          (the `first` row's directory and cursor buffers are allocated
//          inside it); retained, build peak and scratch bytes are printed.
//  dir     the point directory over the product build.
//  query   batch cursor pages over the product build (Candidates, and
//          ExactPoints over its directory); `first` is the first batch of
//          the process, `fresh` is build, directory and one batch in
//          sequence.
//  update  merge of a sorted batch, and compaction of deleted rows, against
//          a full rebuild of the same rows.
// Oracles: a host model of the quantization, a host brute-force
// point-in-closed-box filter over the first queries, and a host count of the
// exact pairs of a whole query set (fresh rows), from the inputs only.

#include "build_study_support.cuh"

namespace {

using namespace study;

constexpr U64 kLeaf = 16;
bool cursors = true;
// Fixtures the selection ran; a run that ran none fails.
int executed = 0;

bool selected(const std::string& name) {
    return only.empty() || std::any_of(only.begin(), only.end(),
                                       [&](const std::string& t) {
                                           return name.find(t) !=
                                                  std::string::npos;
                                       });
}

std::string mib(U64 bytes) {
    return std::to_string(bytes / 1048576.0).substr(0, 7) + "MiB";
}

struct QuerySet {
    std::string name;
    std::vector<Box> host;
    Device<Box> device;
};

std::vector<QuerySet> query_sets(const Points& p, U64 sparse, U64 dense) {
    std::vector<QuerySet> sets;
    for (bool in : {true, false})
        for (auto [label, count, expected] :
             {std::tuple{"sparse", sparse, 4.0},
              std::tuple{"dense", dense, 4096.0}}) {
            QuerySet s{std::string(label) + (in ? " in" : " out"),
                       queries(p, count, expected, in, 7 + sets.size()), {}};
            s.device = Device<Box>(s.host.size());
            s.device.upload(s.host);
            sets.push_back(std::move(s));
        }
    return sets;
}

Pairs collect(const CandidateIndexView& view, const QuerySet& q, U64 prefix,
              CandidateBatchResult result, U64 page) {
    Device<Box> head(std::min<U64>(prefix, q.host.size()));
    head.upload({q.host.begin(), q.host.begin() + head.count});
    Pairs pairs;
    run_batch(view, head, result, page, &pairs);
    return pairs;
}

// Build, directory and query rows for one fixture.
void construction(const Points& p, qt::Config config, U64 sparse, U64 dense,
                  U64 prefix, U64 page) {
    const std::string tag = p.name + " d" + std::to_string(config.max_depth) +
                            "/l" + std::to_string(config.leaf_capacity);
    if (!selected("build " + tag)) return;
    ++executed;
    const U64 n = p.size();
    Device<double> xy(2 * n);
    xy.upload(p.xy);
    Device<std::uint32_t> error(1);
    Baseline base(xy.data, nullptr, n, p.root, config);
    KeyBuild kb(xy.data, n, p.root, config);
    const auto sets = query_sets(p, sparse, dense);
    Built b0;

    static bool first = true;
    if (first && cursors) {
        first = false;
        Phases t;
        t.begin();
        base.take(&b0, base.submit());
        t.mark();
        attach_directory(b0, xy.data, error);
        t.mark();
        run_batch(view_of(b0, n), sets[0].device,
                  CandidateBatchResult::ExactPoints, page, nullptr);
        t.mark();
        t.end();
        report("first " + tag + " " + sets[0].name,
               {"build", "dir", "query", "wall"}, {t.take()});
    }

    // Variants, alternated within each rep: the product, then the same keys
    // and sort in this harness with each key form. Each variant's last
    // output is checked against the model.
    constexpr Keys forms[] = {Keys::fp64, Keys::fp64, Keys::ordered};
    const char* names[] = {"product", "fp64", "ordered"};
    std::vector<std::vector<double>> samples[3];
    std::string why;
    for (int rep = 0; rep <= runs; ++rep) {
        for (int v = 0; v < 3; ++v) {
            if (rep == runs) v ? kb.poison() : base.poison();
            Phases t;
            t.begin();
            int selector = 0;
            if (v == 0) {
                const auto result = base.submit();
                t.mark();
                base.take(&b0, result);
            } else {
                selector = kb.build(t, forms[v]);
            }
            t.end();
            if (rep) samples[v].push_back(t.take()); else t.take();
            if (rep < runs) continue;
            const bool product = v == 0;
            const U64* keys = product ? b0.payload.codes : kb.keys[selector].data;
            const U64* rows = product ? b0.payload.rows : kb.rows[selector].data;
            require((!product || b0.active == n) &&
                        check_structure(p, config.max_depth,
                                        Device<U64>::view(keys, n),
                                        Device<U64>::view(rows, n), &why),
                    tag + " build " + names[v], why);
        }
    }

    report("build " + tag + " product", {"stream", "wall"}, samples[0],
           "retained=" + mib(16 * n) + " peak=" +
               mib(base.req.build_peak_bytes) +
               " scratch=" + mib(base.req.scratch_bytes) + " bits=" +
               std::to_string(2 * config.max_depth + 1));
    for (int v = 1; v < 3; ++v)
        report("build " + tag + " " + names[v], {"keys", "sort", "wall"},
               samples[v]);

    std::vector<std::vector<double>> dir;
    for (int rep = 0; rep <= runs; ++rep) {
        if (rep == runs) b0.directory.poison(), error.poison();
        Phases a;
        a.begin(), attach_directory(b0, xy.data, error), a.end();
        if (rep) dir.push_back({a.take().back()}); else a.take();
    }
    report("dir " + tag, {"product"}, dir, "bytes=" + mib(b0.directory.count));

    if (!cursors) return;
    const auto v0 = view_of(b0, n);
    for (const auto& q : sets) {
        for (auto result : {CandidateBatchResult::Candidates,
                            CandidateBatchResult::ExactPoints}) {
            const bool exact = result == CandidateBatchResult::ExactPoints;
            require(check_pairs(p, q.host, prefix,
                                collect(v0, q, prefix, result, page), exact,
                                &why),
                    tag + " " + q.name, why);
            std::vector<std::vector<double>> t;
            U64 pairs = 0;
            for (int rep = 0; rep <= runs; ++rep) {
                Phases a;
                a.begin();
                pairs = run_batch(v0, q.device, result, page, nullptr);
                a.end();
                if (rep) t.push_back({a.take().back()}); else a.take();
            }
            report("query " + tag + " " + q.name + " Q=" +
                       std::to_string(q.host.size()) +
                       (exact ? " exact" : " candidates"),
                   {"product"}, t, "pairs=" + std::to_string(pairs));
        }
    }

    // The product's build, directory and batch must return the host count of
    // exact pairs. The last repetition starts from a poisoned build,
    // directory and error word, and its build and prefix pairs must pass the
    // model and brute force.
    const U64 expected = host_count(p, sets[0].host);
    std::vector<std::vector<double>> fresh;
    for (int rep = 0; rep <= runs; ++rep) {
        if (rep == runs)
            base.poison(), b0.directory.poison(), error.poison();
        Phases a;
        a.begin();
        base.take(&b0, base.submit());
        attach_directory(b0, xy.data, error);
        const U64 product = run_batch(view_of(b0, n), sets[0].device,
                                      CandidateBatchResult::ExactPoints, page,
                                      nullptr);
        a.end();
        auto ta = a.take();
        if (rep) fresh.push_back({ta.back()});
        require(product == expected, "fresh " + tag,
                "exact pair count differs from the host count");
        if (rep < runs) continue;
        require(b0.active == n &&
                    check_structure(p, config.max_depth,
                                    Device<U64>::view(b0.payload.codes, n),
                                    Device<U64>::view(b0.payload.rows, n),
                                    &why) &&
                    check_pairs(p, sets[0].host, prefix,
                                collect(view_of(b0, n), sets[0], prefix,
                                        CandidateBatchResult::ExactPoints,
                                        page),
                                true, &why),
                "fresh " + tag, why);
    }
    report("fresh " + tag + " " + sets[0].name + " exact", {"product"},
           fresh);
}

enum class Batch { uniform, localized, repeated };

// Batched insert (merge) and delete (compaction) against full rebuilds.
void updates(const Points& p, qt::Config config, double fraction,
             Batch kind) {
    const U64 n = p.size(), m = std::max<U64>(1, U64(fraction * n));
    const bool localized = kind == Batch::localized;
    const std::string tag =
        p.name + " m=" + std::to_string(m) +
        (localized ? " localized"
                   : kind == Batch::repeated ? " repeated" : " uniform");
    if (!selected("update " + tag)) return;
    ++executed;
    // Batch rows n..n+m-1: uniform over the root, packed into a box of about
    // m/n of its area, or repeating base coordinates (keys tied across base
    // and batch, which the merge must order base first).
    std::mt19937_64 rng(m);
    std::uniform_real_distribution<double> unit(0, 1);
    Points all = p;
    const double w = p.root.xmax - p.root.xmin, h = p.root.ymax - p.root.ymin;
    const double side = localized ? std::sqrt(double(m) / n) : 1.0;
    const double x0 = p.root.xmin + (1 - side) * w * unit(rng),
                 y0 = p.root.ymin + (1 - side) * h * unit(rng);
    for (U64 i = 0; i < m; ++i) {
        const U64 r = i * 7919 % n;
        all.xy.push_back(kind == Batch::repeated ? p.xy[2 * r]
                                                 : x0 + side * w * unit(rng));
        all.xy.push_back(kind == Batch::repeated ? p.xy[2 * r + 1]
                                                 : y0 + side * h * unit(rng));
    }
    Device<double> xy(2 * (n + m));
    xy.upload(all.xy);
    const double* batch_xy = xy.data + 2 * n;
    Baseline base(xy.data, nullptr, n, p.root, config),
        rebuild(xy.data, nullptr, n + m, p.root, config);
    Built b, r;
    base.take(&b, base.submit());
    Device<U64> bk[2]{Device<U64>(m), Device<U64>(m)},
        br[2]{Device<U64>(m), Device<U64>(m)}, out_keys(n + m),
        out_rows(n + m), del_keys(n), del_rows(n), kept(1);
    const auto sizes = scratch_bytes(n + m, m);
    Device<std::uint8_t> scratch(
        std::max({sizes.radix, sizes.merge, sizes.select}));
    const std::uint32_t end = 2 * config.max_depth + 1;

    // Deleted rows: m random rows, or up to m base rows inside the batch box.
    std::vector<std::uint8_t> deleted(n, 0), states(n, CUGEO_GEOMETRY_CUDA_NONEMPTY);
    U64 removed = 0;
    for (U64 i = 0; i < n && removed < m; ++i) {
        const U64 row = localized ? i : rng() % n;
        const double x = p.xy[2 * row], y = p.xy[2 * row + 1];
        const bool inside = x >= x0 && x <= x0 + side * w && y >= y0 &&
                            y <= y0 + side * h;
        if ((!localized || inside) && !deleted[row])
            deleted[row] = 1, states[row] = CUGEO_GEOMETRY_CUDA_EMPTY, ++removed;
    }
    Device<std::uint8_t> deleted_d(n), states_d(n), keep(n);
    deleted_d.upload(deleted);
    states_d.upload(states);
    Baseline remaining(xy.data, states_d.data, n, p.root, config);

    std::vector<std::vector<double>> insert, rebuilt, erase, rebuilt_states;
    U64 kept_rows = 0;
    for (int rep = 0; rep <= runs; ++rep) {
        if (rep == runs) {
            for (auto* out : {&bk[0], &bk[1], &br[0], &br[1], &out_keys,
                              &out_rows, &del_keys, &del_rows, &kept})
                out->poison();
            keep.poison(), scratch.poison();
            rebuild.poison(), remaining.poison();
        }
        Phases a, c, d, e;
        a.begin();
        fp64_keys<<<grid_for(m), 256, 0, stream>>>(
            batch_xy, m, p.root, config.max_depth, n, bk[0].data,
            br[0].data);
        a.mark();
        cub::DoubleBuffer<U64> k(bk[0].data, bk[1].data),
            v(br[0].data, br[1].data);
        std::size_t bytes = scratch.count;
        CUDA(cub::DeviceRadixSort::SortPairs(scratch.data, bytes, k, v, m, 0,
                                             int(end), stream));
        a.mark();
        bytes = scratch.count;
        CUDA(cub::DeviceMerge::MergePairs(
            scratch.data, bytes, b.payload.codes, b.payload.rows, n,
            k.Current(), v.Current(), m, out_keys.data, out_rows.data,
            cuda::std::less<>{}, stream));
        a.mark();
        a.end();
        c.begin();
        const auto rebuilt_result = rebuild.submit();
        c.mark();
        rebuild.take(&r, rebuilt_result), c.end();
        d.begin();
        keep_flags<<<grid_for(n), 256, 0, stream>>>(b.payload.rows, n,
                                                    deleted_d.data, keep.data);
        d.mark();
        for (auto [in, out] : {std::pair{b.payload.codes, del_keys.data},
                               std::pair{b.payload.rows, del_rows.data}}) {
            bytes = scratch.count;
            CUDA(cub::DeviceSelect::Flagged(scratch.data, bytes, in, keep.data,
                                            out, kept.data, n, stream));
        }
        CUDA(cudaMemcpyAsync(&kept_rows, kept.data, 8, cudaMemcpyDeviceToHost,
                             stream));
        d.mark();
        d.end();
        Built gone;
        e.begin();
        const auto remaining_result = remaining.submit();
        e.mark();
        remaining.take(&gone, remaining_result), e.end();
        if (rep) {
            insert.push_back(a.take()), rebuilt.push_back(c.take());
            erase.push_back(d.take()), rebuilt_states.push_back(e.take());
        } else {
            a.take(), c.take(), d.take(), e.take();
        }
        if (rep < runs) continue;
        std::string why;
        const auto mk = out_keys.download(n + m), mr = out_rows.download(n + m);
        require(mk == Device<U64>::view(r.payload.codes, n + m) &&
                    mr == Device<U64>::view(r.payload.rows, n + m),
                tag + " insert", "merge differs from the rebuild");
        require(check_structure(all, config.max_depth, mk, mr, &why),
                tag + " insert", why);
        require(kept_rows == gone.active && kept_rows == n - removed,
                tag + " delete", "kept row count differs");
        require(del_keys.download(kept_rows) ==
                        Device<U64>::view(gone.payload.codes, kept_rows) &&
                    del_rows.download(kept_rows) ==
                        Device<U64>::view(gone.payload.rows, kept_rows),
                tag + " delete", "compaction differs from the rebuild");
        require(check_structure(p, config.max_depth, del_keys.download(kept_rows),
                                del_rows.download(kept_rows), &why, &deleted),
                tag + " delete", why);
    }
    report("update insert " + tag + " merge", {"keys", "sort", "merge", "wall"},
           insert, "publish holds " + mib(16 * n) + " old + " +
                       mib(16 * (n + m)) + " new");
    report("update insert " + tag + " rebuild", {"stream", "wall"}, rebuilt);
    report("update delete " + tag + " compact", {"flags", "select", "wall"},
           erase, "removed=" + std::to_string(removed));
    report("update delete " + tag + " rebuild", {"stream", "wall"},
           rebuilt_states);
}

// Every checker accepts a correct result and rejects a corrupted one and an
// empty comparison.
void self_test() {
    const auto p = generate("coincident", 4000, 3);
    const qt::Config config{16, 4};
    Device<double> xy(2 * p.size());
    xy.upload(p.xy);
    Baseline base(xy.data, nullptr, p.size(), p.root, config);
    Built b;
    base.take(&b, base.submit());
    auto keys = Device<U64>::view(b.payload.codes, p.size());
    auto rows = Device<U64>::view(b.payload.rows, p.size());
    std::string why;
    const auto rejects = [&](bool ok, const char* what) {
        require(!ok, std::string("self-test ") + what, "checker accepted");
        std::printf("self-test %-40s rejected: %s\n", what, why.c_str());
    };
    require(check_structure(p, 16, keys, rows, &why), "self-test", why);
    // Corruptions that keep every key equal to its row's model key, so each
    // is caught by the check it targets.
    U64 tie = 1;
    while (tie < keys.size() && keys[tie] != keys[tie - 1]) ++tie;
    REQUIRE(tie < keys.size());
    auto bad_rows = rows;
    std::swap(bad_rows[tie], bad_rows[tie - 1]);
    rejects(check_structure(p, 16, keys, bad_rows, &why),
            "rows out of order within a key");
    auto bad_keys = keys;
    bad_rows = rows;
    std::swap(bad_keys[0], bad_keys.back());
    std::swap(bad_rows[0], bad_rows.back());
    rejects(check_structure(p, 16, bad_keys, bad_rows, &why),
            "keys out of order");
    bad_rows = rows;
    bad_rows[tie] = bad_rows[tie - 1];
    rejects(check_structure(p, 16, keys, bad_rows, &why),
            "repeated row");
    bad_keys = keys;
    ++bad_keys.back();
    rejects(check_structure(p, 16, bad_keys, rows, &why), "wrong key");
    rejects(check_structure(Points{}, 16, {}, {}, &why), "empty build");
    std::vector<std::uint8_t> removed(p.size(), 0);
    removed[rows[0]] = 1;
    require(check_structure(p, 16, {keys.begin() + 1, keys.end()},
                            {rows.begin() + 1, rows.end()}, &why, &removed),
            "self-test", why);
    // Same size, but keeps the removed row and drops another.
    auto kept_keys = keys, kept_rows = rows;
    kept_keys.erase(kept_keys.begin() + 1), kept_rows.erase(kept_rows.begin() + 1);
    rejects(check_structure(p, 16, kept_keys, kept_rows, &why, &removed),
            "removed row kept");
    // A variant whose key step writes nothing sorts the poisoned buffers.
    KeyBuild stale(xy.data, p.size(), p.root, {16, 4});
    stale.poison();
    Phases t;
    t.begin();
    const int sel = stale.sort(t);
    t.end(), t.take();
    rejects(check_structure(p, 16, stale.keys[sel].download(p.size()),
                            stale.rows[sel].download(p.size()), &why),
            "stale output");
    QuerySet q{"self", queries(p, 20, 30, true, 5), {}};
    q.device = Device<Box>(q.host.size());
    q.device.upload(q.host);
    Device<std::uint32_t> error(1);
    attach_directory(b, xy.data, error);
    const auto exact = collect(view_of(b, p.size()), q, 20,
                               CandidateBatchResult::ExactPoints, 7);
    require(check_pairs(p, q.host, 20, exact, true, &why), "self-test", why);
    auto dropped = exact;
    dropped.erase(dropped.begin() + dropped.size() / 2);
    rejects(check_pairs(p, q.host, 20, dropped, true, &why), "dropped pair");
    auto doubled = exact;
    doubled.push_back(exact.front());
    rejects(check_pairs(p, q.host, 20, doubled, false, &why), "repeated pair");
    auto extra = exact;
    for (U64 r = 0; r < p.size(); ++r)
        if (!std::count(exact.begin(), exact.end(), std::pair{U64{0}, r})) {
            extra.push_back({0, r});
            break;
        }
    rejects(check_pairs(p, q.host, 20, extra, true, &why), "non-exact pair");
    auto unsubmitted = exact;
    unsubmitted.insert(unsubmitted.end(), 2, {20, 0});
    rejects(check_pairs(p, q.host, 20, unsubmitted, false, &why),
            "pairs for an unsubmitted query");
    auto outside = exact;
    outside.push_back({0, p.size()});
    rejects(check_pairs(p, q.host, 20, outside, false, &why),
            "candidate row outside the input");
    rejects(check_pairs(p, q.host, 0, {}, true, &why), "no query compared");
    std::puts("build study self-test: PASS");
}

}  // namespace

int main(int argc, char** argv) {
    bool self = false;
    const auto usage = [&] {
        std::fprintf(stderr,
                     "usage: %s [--smoke | --self-test] [--no-cursors] "
                     "[--runs N (1 to 999999)] [--only TEXT]...\n",
                     argv[0]);
        return 2;
    };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke") {
            smoke = true;
        } else if (arg == "--no-cursors") {
            cursors = false;
        } else if (arg == "--self-test") {
            self = true;
        } else if (arg == "--only" && i + 1 < argc &&
                   std::strncmp(argv[i + 1], "--", 2)) {
            only.push_back(argv[++i]);
        } else if (arg == "--runs" && i + 1 < argc) {
            const std::string value = argv[++i];
            runs = value.size() < 7 && value.find_first_not_of("0123456789") ==
                                           std::string::npos
                       ? std::atoi(value.c_str())
                       : 0;
            if (runs < 1) return usage();
        } else {
            return usage();
        }
    }
    CUDA(cudaFree(nullptr));
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (self) {
        self_test();
        return 0;
    }
    if (smoke) {
        runs = 0;
        U64 page = 7;
        for (auto [kind, n, depth, leaf] :
             {std::tuple{"uniform", 20000, 16, 16},
              std::tuple{"clustered", 20000, 16, 16},
              std::tuple{"thin", 20000, 16, 16},
              std::tuple{"coincident", 5000, 31, 4},
              std::tuple{"tiny-root", 3000, 31, 2},
              std::tuple{"uniform", 3000, 31, 1},
              std::tuple{"boundary", 0, 16, 4},
              std::tuple{"boundary", 0, 31, 4}})
            construction(generate(kind, n, 11), {std::uint32_t(depth),
                                                 std::uint64_t(leaf)},
                         100, 10, 110, std::exchange(page, 4096));
        for (double fraction : {0.001, 0.1, 0.5})
            for (auto kind : {Batch::uniform, Batch::localized})
                updates(generate("uniform", 20000, 13), {16, 16}, fraction,
                        kind);
        updates(generate("coincident", 4000, 13), {31, 4}, 0.5,
                Batch::repeated);
        require(executed > 0, "smoke", "the selection ran no fixture");
        std::puts("index build study smoke: PASS");
        return 0;
    }
    // Most in-distribution queries of a coincident fixture return 3/4 of
    // its rows (563M pairs for 1,000 queries over 1M rows), so its batch
    // cursor rows run on 1/100 of the queries and only at 1M rows.
    const bool all_cursors = cursors;
    const auto fixture = [&](const char* kind, U64 n, std::uint32_t depth) {
        const bool coincident = !std::strcmp(kind, "coincident");
        cursors = all_cursors && (!coincident || n <= 1000000);
        construction(generate(kind, n, 11), {depth, kLeaf},
                     coincident ? 1000 : 100000, coincident ? 100 : 10000,
                     16, U64{1} << 22);
        cursors = all_cursors;
    };
    for (const char* kind : {"uniform", "clustered", "thin", "coincident"})
        for (U64 n : {U64{1000000}, U64{6000000}, U64{24000000}})
            fixture(kind, n, 16);
    for (const char* kind : {"uniform", "coincident"})
        fixture(kind, 6000000, 31);
    for (U64 n : {U64{6000000}, U64{24000000}})
        for (double fraction : {1e-4, 1e-3, 1e-2, 1e-1, 0.5})
            for (auto kind : {Batch::uniform, Batch::localized})
                updates(generate("uniform", n, 13), {16, kLeaf}, fraction,
                        kind);
    require(executed > 0, "study", "the selection ran no fixture");
    return 0;
}
