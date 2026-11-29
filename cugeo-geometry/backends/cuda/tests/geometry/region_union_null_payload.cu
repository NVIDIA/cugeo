// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// contracts/region-union.md: NULL rows contribute nothing, including to the
// point cap. Compare matched inputs with and without retained NULL curves;
// stored PostGIS comparisons remain in region_union_oracle. Tier: merge.
#include "region_union_harness.hpp"
#include "src/device/region_union_rows.cuh"

#include <iostream>

namespace {
using namespace union_harness;
namespace detail = ru::detail;

struct Input {
    std::vector<double> xy;
    std::vector<uint64_t> points{0}, rows{0}, middle;
    std::vector<uint8_t> states;
    std::vector<int8_t> weights;
    std::vector<ru::RingRole> roles;

    Input(const std::vector<uint8_t>& state, bool payload) : states(state) {
        for (size_t r = 0; r < states.size(); ++r) {
            const uint64_t first = points.size() - 1;
            if (states[r] == 2) {
                const double x = 3 * r;
                xy.insert(xy.end(), {x, 0, x, 1, x + 1, 1, x + 1, 0, x, 0});
                points.push_back(xy.size() / 2);
                weights.push_back(1);
                roles.push_back(ru::RingRole::kShell);
            } else if (states[r] == 0 && payload) {
                for (int c = 0; c < 2; ++c) {
                    for (int p = 0; p < 17; ++p) xy.insert(xy.end(), {NAN, 1e12});
                    points.push_back(xy.size() / 2);
                    weights.push_back(-1);
                    roles.push_back(ru::RingRole::kHole);
                }
            }
            middle.push_back(first + (points.size() - 1 > first ? 1 : 0));
            rows.push_back(points.size() - 1);
        }
    }
};

struct Uploaded {
    DeviceArray<double> xy;
    DeviceArray<uint64_t> points, rows, middle;
    DeviceArray<uint8_t> states;
    DeviceArray<int8_t> weights;
    DeviceArray<ru::RingRole> roles;
    ru::Curves curves;
    Uploaded(const Input& in)
        : xy(in.xy), points(in.points), rows(in.rows), middle(in.middle), states(in.states),
          weights(in.weights), roles(in.roles),
          curves{xy.data, points.data, rows.data, weights.data, states.data, in.states.size(),
                 in.weights.size(), in.xy.size() / 2} {}
    ru::Selection selection(bool paired) const {
        ru::Selection out;
        if (paired) {
            out.composition = ru::Composition::kOperandSides;
            out.operands = {middle.data, roles.data};
        }
        return out;
    }
};

template <class T>
void equal(const T* data, const std::vector<T>& expected, const char* label) {
    const auto got = DeviceView<T>{data}.host(expected.size());
    expect(got.size() == expected.size() &&
               (got.empty() || std::memcmp(got.data(), expected.data(), got.size() * sizeof(T)) == 0),
           label);
}

void same_result(const ru::Result& got, const ru::Result& expected) {
    expect(got.cuda_status == 0 && expected.cuda_status == 0, "run CUDA status");
    expect(!got.exceeds_points && !expected.exceeds_points, "NULL payload exceeded point cap");
    expect(got.failure == expected.failure && got.failed_row == expected.failed_row &&
               got.failed_stage == expected.failed_stage && got.failure == ru::kNone,
           "NULL payload changed failure");
    expect(got.family_mask == expected.family_mask &&
               got.present_family_mask == expected.present_family_mask, "NULL payload changed families");
}

void run_case(const Uploaded& dirty, const Uploaded& clean, bool paired, const ru::Options& options) {
    TestWorkspace ws;
    TestSink got(dirty.curves.rows), expected(clean.curves.rows);
    const auto a = ru::run(dirty.curves, dirty.selection(paired), ws, got, nullptr, options);
    const auto b = ru::run(clean.curves, clean.selection(paired), ws, expected, nullptr, options);
    same_result(a, b);
    if (options.max_points == 8 && clean.curves.points > 8)
        expect(a.ranges > 1 && b.ranges > 1, "row ranges were not exercised");
    const auto actual_rows = got.rows(), expected_rows = expected.rows();
    expect(actual_rows == expected_rows, "NULL payload changed output rows");
    for (size_t r = 0; r < actual_rows.size(); ++r)
        expect(row_digest(actual_rows[r].first, actual_rows[r].second) ==
                   row_digest(expected_rows[r].first, expected_rows[r].second),
               "NULL payload changed coordinate bits");
    AreaSink areas(dirty.curves.rows), base_areas(clean.curves.rows);
    same_result(ru::run(dirty.curves, dirty.selection(paired), ws, areas, nullptr, options),
                ru::run(clean.curves, clean.selection(paired), ws, base_areas, nullptr, options));
    expect(areas.statuses() == base_areas.statuses(), "NULL payload changed row statuses");
    const auto values = areas.areas(), base = base_areas.areas();
    expect(values == base && (values.empty() ||
               std::memcmp(values.data(), base.data(), values.size() * sizeof(double)) == 0),
           "NULL payload changed area bits");
}

void gather_case(const Uploaded& dirty, const Input& clean, bool paired, int operand) {
    TestWorkspace ws;
    ru::Scope scope(ws);
    ru::Curves got{};
    ru::Selection selected{};
    std::vector<uint64_t> ids(clean.states.size());
    for (size_t r = 0; r < ids.size(); ++r) ids[r] = r;
    DeviceArray<uint64_t> rows(ids);
    const auto selection = dirty.selection(paired);
    const int status = operand < 0
        ? detail::gather_curves(dirty.curves, selection, rows.data, ids.size(), scope, got, selected)
        : detail::operand_curves(dirty.curves, selection, unsigned(operand), scope, got, selected);
    expect(status == 0, "gather CUDA status");
    const bool empty_operand = operand == 1;
    const uint64_t curves = empty_operand ? 0 : clean.weights.size();
    const uint64_t points = empty_operand ? 0 : clean.xy.size() / 2;
    // The gather must size only contributing curves (region-union.md, "Semantics").
    expect(got.rows == clean.states.size() && got.curves == curves && got.points == points,
           "gather counted NULL payload");
    equal(got.row_curves, empty_operand ? std::vector<uint64_t>(got.rows + 1) : clean.rows,
          "gather row offsets");
    equal(got.curve_points, empty_operand ? std::vector<uint64_t>{0} : clean.points,
          "gather curve offsets");
    equal(got.states, clean.states, "gather row states");
    equal(got.weights, empty_operand ? std::vector<int8_t>{} : clean.weights, "gather weights");
    equal(got.xy, empty_operand ? std::vector<double>{} : clean.xy, "gather coordinate bits");
    if (paired) {
        equal(selected.operands.middle, empty_operand ? std::vector<uint64_t>(got.rows) : clean.middle,
              "gather operand boundaries");
        equal(selected.operands.role, empty_operand ? std::vector<ru::RingRole>{} : clean.roles,
              "gather operand roles");
    }
}

class BoundedWorkspace : public TestWorkspace {
  public:
    explicit BoundedWorkspace(uint64_t limit = UINT64_MAX) : limit_(limit) {}
    void* allocate(uint64_t bytes) override {
        if (held() > limit_ || bytes > limit_ - held()) throw std::bad_alloc();
        return TestWorkspace::allocate(bytes);
    }
    void download(void* host, const void* device, uint64_t bytes) override {
        ++downloads;
        TestWorkspace::download(host, device, bytes);
    }
    uint64_t downloads = 0;

  private:
    uint64_t limit_;
};

void bounded_case(bool paired, bool enforce_budget) {
    std::vector<uint8_t> states(257, 2);
    states[0] = 0;
    const Input clean(states, false), dirty(states, true);
    const Uploaded source(dirty), base(clean);
    ru::Options options;
    options.max_points = 32;
    if (paired) options.renode = ru::Renode::kSnapRounding;
    BoundedWorkspace reference;
    AreaSink expected(states.size());
    const auto want = ru::run(base.curves, base.selection(paired), reference, expected, nullptr, options);
    expect(want.ranges > 1, "bounded control did not exercise ranges");
    // Row ranges (region-union.md) retain at most one range's packed input;
    // budget the measured clean peak plus XY and metadata for that range.
    const uint64_t allowance = options.max_points *
        (2 * sizeof(double) + 4 * sizeof(uint64_t) + sizeof(int8_t) + sizeof(uint8_t) +
         sizeof(ru::RingRole)) + 8 * sizeof(uint64_t);
    const uint64_t budget = reference.peak() + allowance;
    BoundedWorkspace limited(enforce_budget ? budget : UINT64_MAX);
    AreaSink got(states.size());
    std::printf("bounded NULL input: budget %llu bytes, whole-column XY %zu bytes\n",
                static_cast<unsigned long long>(budget), clean.xy.size() * sizeof(double));
    const auto result = ru::run(source.curves, source.selection(paired), limited, got, nullptr, options);
    same_result(result, want);
    expect(got.statuses() == expected.statuses(), "bounded run changed statuses");
    expect(got.areas() == expected.areas(), "bounded run changed areas");
    // The same range bounds own the packed totals: NULL payload adds no
    // gather download (region-union.md, "Row ranges").
    expect(limited.downloads == reference.downloads, "NULL ranges added blocking gather reads");
    expect(limited.held() == 0 && reference.held() == 0, "bounded workspace retained allocations");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "all";
        expect(mode == "all" || mode == "run" || mode == "gather" || mode == "bounded" ||
                   mode == "readback",
               "unknown test selection");
        int runs = 0, gathers = 0;
        if (mode != "bounded" && mode != "readback") {
            for (const auto& states : {std::vector<uint8_t>{0}, {0, 0}, {0, 2, 1, 2, 0}, {2, 0, 2}}) {
                const Input clean(states, false), dirty(states, true);
                const Uploaded source(dirty), base(clean);
                for (bool paired : {false, true}) {
                    if (mode != "gather")
                        for (auto noder : {ru::Noder::kFloating, ru::Noder::kSnapRounding})
                            for (uint64_t cap : {uint64_t(8), uint64_t(16), uint64_t(INT32_MAX)}) {
                                ru::Options options;
                                options.noder = noder;
                                options.max_points = cap;
                                run_case(source, base, paired, options);
                                ++runs;
                            }
                    if (mode != "run") {
                        gather_case(source, clean, paired, -1);
                        ++gathers;
                        if (paired)
                            for (int operand : {0, 1}) {
                                gather_case(source, clean, paired, operand);
                                ++gathers;
                            }
                    }
                }
            }
        }
        if (mode == "all" || mode == "bounded" || mode == "readback")
            for (bool paired : {false, true}) bounded_case(paired, mode != "readback");
        std::printf("NULL payload: %d run comparisons, %d gathers passed\n", runs, gathers);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
