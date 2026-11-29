// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: cugeo_geometry_cuda_planned_ranges, the measurement of the region-pair
// cursor's candidate storage and time at large left sides. The right side is
// --n Mi Points uniform on [0, 1000]^2; the left side Q Points uniform on the
// same square, each probed by ST_DWithin at radius 0.5 (about one candidate
// per left row at --n 1). The BVH, packed STR and the quadtree run as
// CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE forces them, over one prepared right index.
//
// usage: cugeo_geometry_cuda_planned_ranges [--n MI] [--q MI,...] [--reps R] [--fit]
//                                    [--fit-from MI] [--fit-max MI]
//                                    [--fit-steps S] [--smoke]
// For each Q of --q (Mi rows), each strategy runs one untimed warm cursor and
// then R timed cursors, the strategies rotated each repetition. --fit instead
// doubles Q from --fit-from up to --fit-max (default 512) until a left side
// or its BVH cursor does not fit (CUGEO_GEOMETRY_CUDA_CAPACITY), bisects S times between
// the last Q that fit and the first that did not, creating each strategy's
// cursor once at every Q it tries, and then times one cursor of each overlay
// that does not decline at the largest Q that fit, or of the BVH when both
// decline, so its time is bounded by --fit-max rather than device memory.
// --smoke runs Q of 2^20 + 3 rows against 2^16 right rows, once.
//
// stdout: RANGES_RUN key=value lines (the device and build), then one line
// per cursor: Q, strategy asked, strategy ran, decline, cursor_bytes (the
// create's retained bytes beyond the indexes': the cursor's storage, batch
// and overlay workspace), peak growth, and the total time as median, min and
// max ms over the timed cursors (t_total: create, every page drained and the
// device synchronized), the emitted pairs and the seconds since start. A FIT
// line names the largest Q that fit and the smallest that did not, or
// capped=1 when --fit-max fit.
// Checks: every strategy drained at one Q emits the same pairs and bbox
// candidates,
// an overlay that does not run declines only CAPACITY, and every status but
// CUGEO_GEOMETRY_CUDA_CAPACITY in --fit fails the run (exit 1). No timing is asserted.

#include "cost_cursor.hpp"

#include <iomanip>
#include <optional>
#include <sstream>

namespace {

using namespace cost_cursor;
using cost_corpus::Column;
using cost_corpus::M;
using region_pair_fixture::fail;

// The status of `status`: CUGEO_GEOMETRY_CUDA_CAPACITY returns false, success true, and
// every other status fails the run.
bool fits(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic, const char* what) {
    if (status == CUGEO_GEOMETRY_CUDA_CAPACITY) return false;
    call(status, diagnostic, what);
    return true;
}

Column points(uint64_t rows, uint64_t seed) {
    Column out;
    generated_rows::Random random{seed};
    out.vertices = rows;
    out.coordinates.resize(rows * 4);
    for (uint64_t i = 0; i < rows; ++i) {
        out.coordinates[4 * i] = random.range(0, cost_corpus::kExtent);
        out.coordinates[4 * i + 1] = random.range(0, cost_corpus::kExtent);
    }
    for (auto* offsets : {&out.row_parts, &out.part_rings, &out.ring_coordinates}) {
        offsets->resize(rows + 1);
        for (uint64_t i = 0; i <= rows; ++i) (*offsets)[i] = i;
    }
    out.states.assign(rows, CUGEO_GEOMETRY_CUDA_NONEMPTY);
    out.families.assign(rows, 1);
    out.dimensions.assign(rows, CUGEO_GEOMETRY_CUDA_XY);
    return out;
}

// A prepared side, or null when it does not fit.
struct Side {
    Owned<cugeo_geometry_cuda_geometry> geometry{nullptr, cugeo_geometry_cuda_geometry_release};
    Owned<cugeo_geometry_cuda_index> index{nullptr, cugeo_geometry_cuda_index_release};
};
bool side(cugeo_geometry_cuda_context* c, uint64_t rows, uint64_t seed, Side* out) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* geometry = nullptr;
    {
        const auto column = points(rows, seed);
        const auto desc = column.geometry(seed);
        if (!fits(cugeo_geometry_cuda_geometry_upload(c, &desc, &geometry, &diagnostic), diagnostic, "upload"))
            return false;
    }
    out->geometry.reset(geometry);
    auto keys = descriptor<cugeo_geometry_cuda_group_keys>();
    keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
    keys.rows = rows;
    cugeo_geometry_cuda_index* index = nullptr;
    if (!fits(cugeo_geometry_cuda_index_prepare(c, geometry, &keys, &index, nullptr, &diagnostic), diagnostic,
              "index prepare"))
        return false;
    out->index.reset(index);
    return true;
}

struct Ran {
    bool fit = false;
    uint64_t ns = 0, cursor_bytes = 0, peak_growth = 0;
    cugeo_geometry_cuda_region_pair_cursor_telemetry telemetry =
        descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
};

const auto started = Clock::now();

// One cursor of `left` against `right` under `knob`, created and, with
// `drain`, drained and synchronized; with `declined`, a cursor whose overlay
// declined is not drained.
Ran run(Device& device, cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right, uint64_t q,
        const char* knob, bool drain, bool declined = true) {
    expect(setenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE", knob, 1) == 0, "candidate evidence knob");
    auto request = descriptor<cugeo_geometry_cuda_region_pair_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    request.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
    request.left_count = q;
    request.radius = 0.5;
    request.expected_left_identity = info_of(left).region_identity;
    request.expected_right_identity = info_of(right).region_identity;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    Ran out;
    const auto growth = [&] {
        if (stats.planned_peak > stats.runtime_baseline)
            out.peak_growth = std::max(out.peak_growth, stats.planned_peak - stats.runtime_baseline);
    };
    cugeo_geometry_cuda_region_pair_cursor* raw = nullptr;
    const auto start = Clock::now();
    if (!fits(cugeo_geometry_cuda_region_pair_cursor_create(c, left, right, &request, &raw, &stats, &diagnostic),
              diagnostic, "region-pair cursor create"))
        return out;
    Owned<cugeo_geometry_cuda_region_pair_cursor> cursor(raw, cugeo_geometry_cuda_region_pair_cursor_release);
    growth();
    call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(raw, &out.telemetry, &diagnostic), diagnostic,
         "telemetry");
    out.cursor_bytes = stats.retained_bytes - out.telemetry.retained_index_bytes;
    if (!declined && out.telemetry.candidate_decline != CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE) {
        out.fit = true;
        return out;
    }
    while (drain) {
        auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_info(raw, &info, &diagnostic), diagnostic, "cursor info");
        if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        cugeo_geometry_cuda_result* page = nullptr;
        stats = descriptor<cugeo_geometry_cuda_stats>();
        if (!fits(cugeo_geometry_cuda_region_pair_cursor_next(raw, kRows, &page, &stats, &diagnostic), diagnostic,
                  "region-pair cursor next"))
            return out;
        Owned<cugeo_geometry_cuda_result> result(page, cugeo_geometry_cuda_result_release);
        growth();
    }
    device.synchronize();
    out.ns = uint64_t(std::chrono::nanoseconds(Clock::now() - start).count());
    call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(raw, &out.telemetry, &diagnostic), diagnostic,
         "telemetry");
    out.fit = true;
    return out;
}

constexpr const char* kKnobs[] = {"binary_bvh", "packed_str", "quadtree"};

void print(uint64_t q, int k, const Ran& ran, std::vector<uint64_t> ns) {
    const auto& t = ran.telemetry;
    std::sort(ns.begin(), ns.end());
    const auto ms = [](uint64_t v) { return double(v) / 1e6; };
    std::cout << std::fixed << std::setprecision(1) << "q=" << q << " asked=" << kKnobs[k]
              << " fit=" << ran.fit << " ran=" << strategy_name(t.candidate_strategy)
              << " decline=" << decline_name(t.candidate_decline)
              << " cursor_bytes=" << ran.cursor_bytes << " peak_growth=" << ran.peak_growth;
    if (ns.empty())
        std::cout << " t_total_ms=-";
    else
        std::cout << " t_total_ms=" << ms(ns[ns.size() / 2]) << " min=" << ms(ns.front())
                  << " max=" << ms(ns.back()) << " n=" << ns.size();
    std::cout << " pairs=" << t.emitted_pairs << " elapsed_s="
              << std::chrono::duration<double>(Clock::now() - started).count() << '\n'
              << std::flush;
}

// An overlay that runs the BVH declined CAPACITY.
void expect_capacity(int k, const cugeo_geometry_cuda_region_pair_cursor_telemetry& t) {
    expect(k == 0 || t.candidate_strategy != CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH ||
               t.candidate_decline == CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY,
           "an overlay ran the BVH with a decline other than CAPACITY");
}

// Runs every strategy at `q` rows of `left`, once warm and `reps` timed, or
// without `drain` only creates each once; prints one line each. False when
// the BVH cursor does not fit.
bool measure(Device& device, cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right, uint64_t q,
             int reps, bool drain) {
    Ran warm[3];
    std::vector<uint64_t> times[3];
    for (int k = 0; k < 3; ++k) warm[k] = run(device, c, left, right, q, kKnobs[k], drain);
    for (int r = 0; r < reps; ++r)
        for (int i = 0; i < 3; ++i) {
            const int k = (r + i) % 3;
            const auto timed = run(device, c, left, right, q, kKnobs[k], true);
            if (timed.fit) times[k].push_back(timed.ns);
        }
    const auto& bvh = warm[0].telemetry;
    for (int k = 0; k < 3; ++k) {
        const auto& t = warm[k].telemetry;
        print(q, k, warm[k], times[k]);
        if (!warm[k].fit || !warm[0].fit) continue;
        expect(!drain || (t.emitted_pairs == bvh.emitted_pairs &&
                          t.bbox_candidate_pairs == bvh.bbox_candidate_pairs),
               "strategies differ in pairs or candidates");
        expect_capacity(k, t);
    }
    return warm[0].fit;
}

// Times one cursor of each overlay that does not decline at `q` rows, or of
// the BVH when both decline; prints one line each.
void largest(Device& device, cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_index* right, uint64_t q) {
    Side left;
    expect(side(c, q, 72, &left), "the largest left side no longer fits");
    std::optional<cugeo_geometry_cuda_region_pair_cursor_telemetry> drained;
    for (int k : {1, 2, 0}) {
        if (k == 0 && drained) break;
        const auto ran = run(device, c, left.index.get(), right, q, kKnobs[k], true, k == 0);
        expect(ran.fit, "a cursor at the largest left side does not fit");
        const auto& t = ran.telemetry;
        expect_capacity(k, t);
        const bool timed = k == 0 || t.candidate_decline == CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE;
        print(q, k, ran, timed ? std::vector<uint64_t>{ran.ns} : std::vector<uint64_t>{});
        if (!timed) continue;
        expect(!drained || (t.emitted_pairs == drained->emitted_pairs &&
                            t.bbox_candidate_pairs == drained->bbox_candidate_pairs),
               "strategies differ in pairs or candidates");
        drained = t;
    }
}

// Whether a left side of `q` rows fits and its BVH cursor runs; measures it.
bool attempt(Device& device, cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_index* right, uint64_t q, int reps,
             bool drain = true) {
    Side left;
    if (!side(c, q, 72, &left)) {
        std::cout << "q=" << q << " left side does not fit\n" << std::flush;
        return false;
    }
    return measure(device, c, left.index.get(), right, q, reps, drain);
}

std::vector<uint64_t> list(const std::string& text) {
    std::vector<uint64_t> out;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) out.push_back(std::stoull(item) * M);
    return out;
}

}  // namespace

int main(int argc, char** argv) try {
    uint64_t n = M, fit_from = 16 * M, fit_max = 512 * M;
    std::vector<uint64_t> qs{M, 10 * M};
    int reps = 5, fit_steps = 3;
    bool fit = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&] {
            expect(i + 1 < argc, arg + " needs a value");
            return std::string(argv[++i]);
        };
        if (arg == "--n") n = std::stoull(value()) * M;
        else if (arg == "--q") qs = list(value());
        else if (arg == "--reps") reps = std::stoi(value());
        else if (arg == "--fit") fit = true;
        else if (arg == "--fit-from") fit_from = std::stoull(value()) * M;
        else if (arg == "--fit-max") fit_max = std::stoull(value()) * M;
        else if (arg == "--fit-steps") fit_steps = std::stoi(value());
        else if (arg == "--smoke") n = 64 * 1024, qs = {M + 3}, reps = 1;
        else fail("unknown argument " + arg);
    }
    Device device;
    print_run(std::cout, device, "RANGES_RUN");
    auto context = make_context();
    Side right;
    expect(side(context.get(), n, 71, &right), "the right side does not fit");
    if (!fit) {
        for (const auto q : qs)
            expect(attempt(device, context.get(), right.index.get(), q, reps),
                   "a BVH cursor does not fit");
        return 0;
    }
    expect(fit_from <= fit_max, "--fit-from above --fit-max");
    uint64_t good = 0, bad = fit_from;
    bool capped = false;
    while (attempt(device, context.get(), right.index.get(), bad, 0, false)) {
        good = bad;
        if (bad == fit_max) {
            capped = true;
            break;
        }
        bad = std::min(bad * 2, fit_max);
    }
    for (int s = 0; s < fit_steps && good && !capped; ++s) {
        const auto middle = good + (bad - good) / 2;
        (attempt(device, context.get(), right.index.get(), middle, 0, false) ? good : bad) = middle;
    }
    std::cout << "FIT largest=" << good;
    if (capped)
        std::cout << " capped=1\n";
    else
        std::cout << " smallest_refused=" << bad << '\n';
    if (good) largest(device, context.get(), right.index.get(), good);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
