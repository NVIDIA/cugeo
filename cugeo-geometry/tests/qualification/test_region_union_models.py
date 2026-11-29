# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Serial host execution of source-bound precision and labelling primitives.

These checks use the NULL/demand contract, binary64 arithmetic, independent
labelling models and the documented refusal/retry policy. They do not execute CUDA or
qualify parallel scheduling, allocation, or the complete geometry operation.
"""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction


ROOT = Path(__file__).resolve().parents[2] / "backends/cuda"


def definition(path, name):
    text = path.read_text()
    start = text.index(name)
    start = text.rfind("\n", 0, start) + 1
    brace = text.index("{", start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return text[start:end]


PREFIX = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>
#define __global__
#define __device__
#define __forceinline__ inline
using std::isfinite;
using std::min;
constexpr uint8_t CUGEO_GEOMETRY_CUDA_NULL = 0;
constexpr uint64_t kNone64 = UINT64_MAX;
constexpr int8_t kUnknownLocation = -1;
constexpr uint32_t kNumericRange = 6, kAreaMismatch = 8, kInvalidOperand = 7;
constexpr uint32_t kRowOk = UINT32_MAX;
namespace segments {
uint64_t thread_index() { return 0; }
uint64_t thread_count() { return 1; }
}
using segments::thread_index;
using segments::thread_count;
struct Point { double x, y; };
struct Lines {
    const Point* xy;
    const uint64_t* line_points;
    const uint64_t* row_lines;
    const uint64_t* line_of;
    uint64_t rows, lines, points;
    const uint8_t* states;
    uint64_t row_point_begin(uint64_t r) const { return line_points[row_lines[r]]; }
    uint64_t row_of(uint64_t line) const {
        return std::upper_bound(row_lines, row_lines + rows + 1, line) - row_lines - 1;
    }
};
struct Failures { uint64_t* word; uint32_t* status; uint32_t stage; };
void fail(Failures f, uint64_t row, uint32_t reason) {
    *f.word = std::min(*f.word, (row << 4) | reason);
    f.status[row] = std::min(f.status[row], (f.stage << 8) | reason);
}
void atomicExch(uint32_t* p, uint32_t v) { *p = v; }
void atomicMin(unsigned long long* p, unsigned long long v) {
    uint64_t current;
    std::memcpy(&current, p, sizeof current);
    current = std::min(current, uint64_t(v));
    std::memcpy(p, &current, sizeof current);
}
double __dmul_rn(double a, double b) { return a * b; }
double __dsub_rn(double a, double b) { return a - b; }
namespace geometry::planar {
double mul(double a, double b) { return a * b; }
double div(double a, double b) { return a / b; }
double sub(double a, double b) { return a - b; }
double add(double a, double b) { return a + b; }
}
namespace planar = geometry::planar;
"""

NUMERIC_MAIN = r"""
int main() {
    std::vector<Point> xy(25, {0, 0});
    xy[0].x = NAN;
    const std::vector<uint64_t> points{0, 5, 7, 12, 12, 17, 18, 23, 25};
    const std::vector<uint64_t> rows{0, 2, 3, 4, 6, 7, 8};
    const std::vector<uint8_t> states{0, 2, 1, 2, 0, 2};
    const std::vector<double> precision{NAN, 1, NAN, NAN, INFINITY, 1};
    unsigned checks = 0;
    for (const auto range : {std::pair{0u, 6u}, {0u, 3u}, {3u, 6u}, {1u, 2u}, {4u, 5u}}) {
        const auto first = range.first, last = range.second;
        const uint64_t c0 = rows[first], c1 = rows[last];
        const uint64_t v0 = points[c0], v1 = points[c1];
        std::vector<uint64_t> local_points, local_rows, owners;
        for (uint64_t c = c0; c <= c1; ++c) local_points.push_back(points[c] - v0);
        for (unsigned r = first; r <= last; ++r) local_rows.push_back(rows[r] - c0);
        for (uint64_t c = c0; c < c1; ++c)
            for (uint64_t v = points[c]; v < points[c + 1]; ++v) owners.push_back(c - c0);
        Lines input{xy.data() + v0, local_points.data(), local_rows.data(), owners.data(),
                    last - first, c1 - c0, v1 - v0, states.data() + first};
        for (bool decimal : {false, true}) {
            std::vector<double> owned(input.rows), tolerance(input.rows);
            if (decimal)
                decimal_frames_kernel(input, precision.data() + first, owned.data(), tolerance.data());
            else std::copy(precision.begin() + first, precision.begin() + last, tolerance.begin());
            std::vector<uint32_t> status(input.rows, UINT32_MAX), bad(input.rows, 0);
            uint64_t word = UINT64_MAX;
            numeric_rows_kernel(input, tolerance.data(), {&word, status.data(), 1}, bad.data());
            std::vector<uint64_t> offsets(input.points + 1);
            numeric_points_kernel(input, bad.data(), offsets.data());
            uint64_t kept = 0;
            for (auto& value : offsets) { const auto flag = value; value = kept; kept += flag; }
            std::vector<Point> compacted(kept);
            std::vector<uint64_t> output_lines(input.lines + 1), output_owners(kept);
            compact_kernel(input, input.xy, offsets.data(), compacted.data(), output_lines.data(),
                           output_owners.data());
            for (unsigned r = 0; r < input.rows; ++r) {
                const unsigned global = first + r;
                const bool invalid = global == 3;
                const bool null = states[global] == 0;
                const uint32_t expected = invalid ? (1u << 8) | kNumericRange : UINT32_MAX;
                if (status[r] != expected || bad[r] != unsigned(null || invalid)) return 10;
                if (decimal && (null || global == 2) &&
                    (owned[r] != 1 || tolerance[r] != 0)) return 11;
                for (uint64_t c = local_rows[r]; c < local_rows[r + 1]; ++c) {
                    const auto count = output_lines[c + 1] - output_lines[c];
                    const auto expected_count = null || invalid ? 0 : local_points[c + 1] - local_points[c];
                    if (count != expected_count) return 12;
                    for (uint64_t v = output_lines[c]; v < output_lines[c + 1]; ++v)
                        if (output_owners[v] != c) return 13;
                }
                ++checks;
            }
            const uint64_t expected_word = first <= 3 && 3 < last
                ? (uint64_t(3 - first) << 4) | kNumericRange : UINT64_MAX;
            if (word != expected_word) return 14;
        }
    }
    // A present nonfinite coordinate remains an error even with valid precision.
    uint64_t points_one[]{0, 1}, rows_one[]{0, 1}, owner_one[]{0};
    uint8_t present[]{2};
    Lines nonfinite{xy.data(), points_one, rows_one, owner_one, 1, 1, 1, present};
    uint64_t word = UINT64_MAX;
    uint32_t status = UINT32_MAX, bad = 0;
    double tolerance = 0;
    numeric_rows_kernel(nonfinite, &tolerance, {&word, &status, 1}, &bad);
    if (status != ((1u << 8) | kNumericRange) || !bad) return 15;
    std::cout << "precision demand: " << checks << " row/mode/range checks; present numeric guard\n";
}
"""

ARITHMETIC_MAIN = r"""
int main() {
    const double inputs[]{2, .25, NAN, 0, INFINITY, INFINITY, 0, 0, 0, 0};
    double results[]{1.25, 1, INFINITY, NAN, INFINITY};
    const bool consistent[]{false, false, false, false, true};
    uint8_t states[]{2, 2, 2, 2, 2};
    uint32_t status[5];
    std::fill(status, status + 5, UINT32_MAX);
    uint64_t word = UINT64_MAX;
    check_operand_areas_kernel(5, states, status, inputs, results, {&word, status, 7});
    for (unsigned r = 0; r < 5; ++r) {
        if ((status[r] == UINT32_MAX) != consistent[r]) return 20;
        if (!consistent[r] && results[r] != 0) return 23;
    }
    Point p[]{ {4.85535062102235e19, 0}, {-4.85535062102235e19, -0.0} };
    uint64_t offsets[]{0, 2}, rows[]{0, 1}, owners[]{0, 0};
    double scales[]{1e-6};
    Lines lines{p, offsets, rows, owners, 1, 1, 2, states};
    Point original[2], rounded[2];
    status[0] = UINT32_MAX;
    decimal_points_kernel(lines, scales, {&word, status, 1}, original, rounded);
    for (unsigned v = 0; v < 2; ++v) {
        // The incidence point scales the original point; vertex rounding divides by the grid size.
        volatile double expected_incidence = p[v].x * scales[0];
        volatile double grid = std::round(1.0 / scales[0]);
        volatile double position = p[v].x / grid;
        const double expected_vertex = std::floor(position + .5);
        if (original[v].x != expected_incidence || rounded[v].x != expected_vertex) return 21;
    }
    if (original[0].x == p[0].x / 1e6 || status[0] != UINT32_MAX) return 22;
    std::cout << "arithmetic: 5 IEEE area outcomes; 2 independent coarse-grid views\n";
}
"""

LINEAR_MAIN = r"""
int main() {
    unsigned checks = 0;
    for (bool own_operand : {false, true}) {
      for (int8_t first : {int8_t(0), int8_t(1)}) {
        std::vector<OperandSide> sides(6);
        sides[0].line = first;
        sides[4].line = 1 - first;
        sides[0].present = sides[4].present = own_operand;
        const Star stars[]{ {0,0,1,0,0,0}, {0,0,1,0,0,2},
                             {1,0,0,0,0,3}, {1,0,2,0,0,4} };
        uint64_t parent[]{kNone64, 1, kNone64};
        uint64_t seeds[]{kNone64, kNone64, kNone64};
        OperandSides labels{sides.data(), nullptr, nullptr};
        Lines runs{};
        runs.lines = 3;
        component_seeds_kernel(stars, 4, labels, 0, parent, seeds);
        linear_locations_kernel(runs, 0, labels, parent, seeds);
        // OverlayLabeller starts its deque from eligible input edges in insertion order.
        const int8_t expected = own_operand ? first : kUnknownLocation;
        if (sides[2].line != expected) return 30;
        ++checks;
      }
    }
    for (int8_t first : {int8_t(0), int8_t(1)}) {
        std::vector<OperandSide> sides(6);
        sides[0].line = first;
        sides[2].line = 1 - first;
        sides[0].present = sides[2].present = 1;
        const Star stars[]{ {0,0,1,0,0,0}, {0,0,0,1,0,2}, {0,0,-1,0,0,4} };
        uint64_t parent[]{kNone64, kNone64, 2};
        uint64_t seeds[]{kNone64, kNone64, kNone64};
        OperandSides labels{sides.data(), nullptr, nullptr};
        Lines runs{};
        runs.lines = 3;
        component_seeds_kernel(stars, 3, labels, 0, parent, seeds);
        linear_locations_kernel(runs, 0, labels, parent, seeds);
        if (sides[4].line != first) return 31;
        ++checks;
    }
    std::cout << "linear labels: " << checks << " eligible/partner/first-seed controls\n";
}
"""

NODE_MAIN = r"""
int main() {
    const Star stars[]{ {0,0,1,0,0,0}, {0,0,0,1,0,2} };
    std::vector<OperandSide> sides(4);
    sides[0].delta = sides[2].delta = 1;
    sides[0].right = 0;
    sides[0].left = 1;
    sides[2].right = 1;
    sides[2].left = 1;
    OperandSides labels{sides.data(), nullptr, nullptr};
    int8_t endpoints[8];
    uint64_t word = UINT64_MAX;
    uint32_t status = UINT32_MAX;
    node_locations_kernel(stars, 1, labels, endpoints, {&word, &status, 1});
    if (status != UINT32_MAX) return 40;
    node_locations_kernel(stars, 2, labels, endpoints, {&word, &status, 1});
    if (status != UINT32_MAX) return 41;
    sides[2].right = 0;
    node_locations_kernel(stars, 2, labels, endpoints, {&word, &status, 1});
    if (status != ((1u << 8) | kInvalidOperand)) return 42;
    std::cout << "node labels: dangling/start-sector acceptance; genuine boundary conflict\n";
}
"""


READERS_MAIN = r"""
#include <sys/mman.h>
#include <unistd.h>
int main() {
    const auto page = size_t(sysconf(_SC_PAGESIZE));
    auto* xy = static_cast<Point*>(mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (xy == MAP_FAILED) return 60;
    const uint64_t n = page / sizeof(Point);
    xy[n] = {12, 20}; xy[n + 1] = {14, 20};
    xy[n + 2] = {14, 23}; xy[n + 3] = {12, 20};
    if (mprotect(xy, page, PROT_NONE)) return 61;
    uint64_t points[]{0, n, n + 4}, rows[]{0, 1, 2};
    std::vector<uint64_t> owners(n + 4, 0);
    std::fill(owners.begin() + n, owners.end(), 1);
    uint8_t states[]{CUGEO_GEOMETRY_CUDA_NULL, 2};
    Lines lines{xy, points, rows, owners.data(), 2, 2, n + 4, states};
    unsigned checks = 0;
    for (unsigned first : {0u, 1u}) {
        const uint64_t base = points[first];
        uint64_t local_points[]{0, points[first + 1] - base, n + 4 - base};
        uint64_t local_rows[]{0, 1, 2};
        std::vector<uint64_t> local_owners(n + 4 - base);
        for (uint64_t v = base; v < n + 4; ++v) local_owners[v - base] = owners[v] - first;
        Lines part{xy + base, local_points, local_rows, local_owners.data(),
                   2 - first, 2 - first, n + 4 - base, states + first};
        uint64_t counts[3]{};
        count_blocks_kernel(part, counts);
        std::vector<uint64_t> offsets(part.rows + 1);
        std::partial_sum(counts, counts + part.rows, offsets.begin() + 1);
        std::vector<Block> blocks(offsets.back());
        std::cout << "reader phase: block bounds\n" << std::flush;
        build_blocks_kernel(part, offsets.data(), blocks.size(), blocks.data());
        if (blocks.size() != 1 || blocks[0].first != n - base ||
            blocks[0].min_x != 12 || blocks[0].max_x != 14 ||
            blocks[0].min_y != 20 || blocks[0].max_y != 23) return 62;
        std::vector<uint32_t> selected;
        for (uint64_t v = 0; v < part.points; ++v)
            if (IsSegment{part}(v)) selected.push_back(uint32_t(v));
        const std::vector<uint32_t> expected{uint32_t(n - base), uint32_t(n + 1 - base),
                                              uint32_t(n + 2 - base)};
        if (selected != expected) return 63;
        uint32_t row_offsets[]{0, first ? 3u : 0u, 3};
        Point origin[2]{};
        origins_kernel(part, selected.data(), row_offsets, origin);
        if (origin[1 - first].x != 12 || origin[1 - first].y != 20) return 64;
        for (auto v : selected) {
            const Box box = segment_box(part, v, origin[1 - first]);
            if (box.min_x < 0 || box.max_x > 2 || box.min_y < 0 || box.max_y > 3) return 65;
        }
        std::vector<Node> endpoints(2 * part.lines);
        std::cout << "reader phase: endpoints/collapse\n" << std::flush;
        endpoints_kernel(part, endpoints.data());
        if (endpoints[2 * (1 - first)].vertex != n - base ||
            endpoints[2 * (1 - first)].x != 12 ||
            endpoints[2 * (1 - first) + 1].y != 20) return 66;
        unsigned long long collapsed = 0;
        collapsed_kernel<false>(part, nullptr, 0, nullptr, &collapsed, nullptr);
        if (collapsed) return 67;
        std::vector<unsigned long long> magnitude(part.rows);
        std::cout << "reader phase: original extent\n" << std::flush;
        extent_kernel(part, magnitude.data());
        if (magnitude[1 - first] != magnitude_bits(23)) return 68;
        uint8_t row_ok[]{1, 1};
        std::cout << "reader phase: weighted closure\n" << std::flush;
        open_curves_kernel(part, row_ok);
        if (row_ok[0] != 1 || row_ok[1 - first] != 1) return 80;
        ++checks;
    }
    Lines nulls = lines;
    nulls.rows = nulls.lines = 1;
    nulls.points = n;
    uint64_t null_counts[2]{};
    count_blocks_kernel(nulls, null_counts);
    if (null_counts[0] || null_counts[1] || IsSegment{nulls}(0)) return 77;
    Node null_endpoints[2];
    endpoints_kernel(nulls, null_endpoints);
    if (null_endpoints[0].vertex != kNone64 || null_endpoints[1].vertex != kNone64) return 78;
    unsigned long long null_extent = 0;
    extent_kernel(nulls, &null_extent);
    if (null_extent) return 79;
    ++checks;
    Curves input{reinterpret_cast<const double*>(xy), points, rows, nullptr, states, 2, 2, n + 4};
    CurveRows source{input, {}, nullptr, -1};
    auto gather = [](CurveRows selected, PairSpan origin) {
        PairSpan spans[3];
        curve_spans_kernel(selected, 2, spans);
        PairSpan total = origin;
        for (auto& span : spans) {
            const auto size = span;
            span = total;
            total.curves += size.curves;
            total.points += size.points;
        }
        const auto count = total.points - origin.points;
        std::vector<double> result(2 * count, -99);
        gather_points_kernel(selected, 2, spans, count, result.data());
        return result;
    };
    const std::vector<double> expected_xy{12, 20, 14, 20, 14, 23, 12, 20};
    std::cout << "reader phase: gather\n" << std::flush;
    if (gather(source, {0, 0}) != expected_xy) return 69;
    if (gather(source, {3, 7}) != expected_xy) return 82;
    uint64_t reordered[]{1, 0};
    source.rows = reordered;
    if (gather(source, {0, 0}) != expected_xy) return 75;
    if (gather(source, {3, 7}) != expected_xy) return 83;
    if (mprotect(xy, page, PROT_READ | PROT_WRITE)) return 70;
    for (uint64_t v = 0; v < n; ++v) xy[v] = {double(v), 0};
    lines.states = nullptr;
    if (!IsSegment{lines}(0) || IsSegment{lines}(n - 1)) return 71;
    uint64_t counts[3]{};
    count_blocks_kernel(lines, counts);
    if (counts[0] != (n + 31) / 32 || counts[1] != 1) return 72;
    xy[0].x = NAN;
    states[0] = 2;
    lines.states = states;
    if (!IsSegment{lines}(0)) return 73;
    Node endpoints[4];
    endpoints_kernel(lines, endpoints);
    if (!std::isnan(endpoints[0].x)) return 74;
    uint8_t row_ok[]{1, 1};
    open_curves_kernel(lines, row_ok);
    if (row_ok[0] != 0 || row_ok[1] != 1) return 81;
    source.rows = nullptr;
    source.in.states = nullptr;
    const auto gathered = gather(source, {0, 0});
    if (gathered.size() != 2 * (n + 4) || !std::isnan(gathered[0])) return 76;
    munmap(xy, 2 * page);
    std::cout << "source demand: " << checks << " whole/sliced protected-page controls; "
                 "tree/block/endpoints/collapse/extent/gather; zero/nonzero gather origins; "
                 "absent states and present invalid retained\n";
}
"""


DECIMAL_GRID_MAIN = r"""
int main() {
    const std::vector<double> scales{SCALE_VALUES};
    const std::vector<int> binades{BINADE_VALUES};
    std::vector<double> observed = scales;
    unsigned nearby = 0;
    for (size_t row = 0; row < scales.size(); ++row) {
        if (std::ilogb(scales[row]) != binades[row]) return 50;
        if (row && binades[row] - binades[row - 1] < 3) return 51;
        if (!decimal_grid_matches(observed[row], scales[row])) {
            std::cerr << "decimal grid/row mismatch at " << row << '\n';
            return 52;
        }
        const int exponent = int(row) - 295;
        for (double direction : {0.0, double(INFINITY)}) {
            const double adjacent = std::nextafter(scales[row], direction);
            const bool normalized = exponent < 0 || exponent >= 11;
            if (decimal_grid_matches(adjacent, scales[row]) != normalized) return 53;
            nearby += normalized;
        }
        for (double factor : {0.1, 1.1, 10.0})
            if (decimal_grid_matches(scales[row] * factor, scales[row])) return 59;
        const double off_grid = std::nextafter(std::nextafter(std::nextafter(
            std::nextafter(scales[row], INFINITY), INFINITY), INFINITY), INFINITY);
        if (decimal_grid_matches(off_grid, scales[row])) return 60;
        if (row + 1 < scales.size() &&
            decimal_grid_matches(scales[row + 1], scales[row])) return 54;
    }
    std::rotate(observed.begin(), observed.begin() + 1, observed.end());
    for (size_t row = 0; row < scales.size(); ++row)
        if (decimal_grid_matches(observed[row], scales[row])) return 55;
    observed = scales;
    if (std::memcmp(observed.data(), scales.data(), scales.size() * sizeof(double))) return 56;
    for (size_t row = 0; row < scales.size(); ++row)
        if (!decimal_grid_matches(observed[row], scales[row])) return 57;
    struct Sentinel { double actual, scalar; bool matches; };
    const Sentinel sentinels[]{
        {0.0, 0.0, true}, {-0.0, 0.0, false}, {INFINITY, INFINITY, true},
        {-INFINITY, INFINITY, false}, {NAN, NAN, true}, {INFINITY, NAN, false},
        {1, NAN, false}, {0, 1, false}, {-1, 1, false}, {NAN, 1, false},
        {INFINITY, 1, false}, {1, INFINITY, false}, {1, 0, false}, {1, -1, false}};
    for (const auto& value : sentinels)
        if (decimal_grid_matches(value.actual, value.scalar) != value.matches) return 58;
    std::cout << "decimal classes: " << scales.size() << " exact rational classes; "
              << nearby << " normalized nearby values; 3-ULP bound; wrong decades/10-percent/rows rejected; "
                 "integer normalization and sentinels preserved\n";
}
"""


def label_records():
    source = "src/device/region_union_operand_sides.cu"
    return "\n".join([
        definition(ROOT / "src/device/region_union_stars.cuh", "struct Star {") + ";",
        definition(ROOT / "src/device/region_union_stars.cuh", "__device__ inline bool same_node("),
        definition(ROOT / "src/device/region_union_operand_sides.cuh", "struct OperandSide {") + ";",
        definition(ROOT / "src/device/region_union_operand_sides.cuh", "struct OperandSides {") + ";",
        definition(ROOT / source, "__device__ bool node_start("),
    ])


class RegionUnionHostModels(unittest.TestCase):
    def compile_run(self, name, functions, main, extra="", prefix=PREFIX):
        with tempfile.TemporaryDirectory(prefix="region-union-model-") as directory:
            path = Path(directory)
            source = path / "model.cpp"
            source.write_text(prefix + extra + "\n".join(
                definition(ROOT / filename, function) for filename, function in functions) + main)
            binary = path / "model"
            command = shlex.split(os.environ.get("CXX", "c++")) + [
                "-std=c++17", "-O1", "-ffp-contract=off", str(source), "-o", str(binary)]
            evidence = os.environ.get("CUGEO_HOST_MODEL_EVIDENCE")
            if evidence:
                evidence = Path(evidence)
                evidence.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, evidence / f"{name}.cpp")
            built = subprocess.run(command, capture_output=True, text=True, check=False)
            if evidence:
                (evidence / f"{name}.compile.stderr").write_text(built.stderr)
            if built.returncode:
                raise RuntimeError(built.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
            if evidence:
                shutil.copy2(binary, evidence / name)
                (evidence / f"{name}.stdout").write_text(result.stdout)
                (evidence / f"{name}.stderr").write_text(result.stderr)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(result.stdout.strip(), "host model compared nothing")
            print(result.stdout, end="")

    def test_null_precision_and_ranges(self):
        tolerance = "src/device/region_union_tolerance.cuh"
        self.compile_run("precision", [
            ("src/device/region_union_snap.cu", "__global__ void decimal_frames_kernel("),
            (tolerance, "__global__ void numeric_rows_kernel("),
            (tolerance, "__global__ void numeric_points_kernel("),
            (tolerance, "__global__ void compact_kernel("),
        ], NUMERIC_MAIN)

    def test_ieee_area_and_decimal_incidence(self):
        grid = "src/geometry/grid_predicates.cuh"
        extra = "namespace pg {\n" + "\n".join(definition(ROOT / grid, function) for function in (
            "__device__ inline double decimal_round(",
            "__device__ inline double decimal_grid_size(",
            "__device__ inline double decimal_position(",
        )) + "\n}\n"
        self.compile_run("arithmetic", [
            ("src/device/region_union_areas.cu", "__global__ void check_operand_areas_kernel("),
            ("src/device/region_union_snap.cu", "__global__ void decimal_points_kernel("),
        ], ARITHMETIC_MAIN, extra)

    def test_linear_seed_authority(self):
        source = "src/device/region_union_operand_sides.cu"
        self.compile_run("linear", [
            (source, "__global__ void component_seeds_kernel("),
            (source, "__global__ void linear_locations_kernel("),
        ], LINEAR_MAIN, label_records())

    def test_node_propagation_boundaries(self):
        self.compile_run("node", [
            ("src/device/region_union_operand_sides.cu", "__global__ void node_locations_kernel("),
        ], NODE_MAIN, label_records())

    def test_endpoint_conflicts(self):
        extra = label_records() + "\n#include <cstdlib>\n"
        extra += "template <class Attempt, class Failed>\n" + definition(
            ROOT / "src/device/region_union_paired.cuh", "bool retry_failed_pairs(")
        main = r"""
int main() {
    const Point xy[]{{0,0},{4,0},{4,0},{0,0},{1,1},{1,1}};
    const uint64_t offsets[]{0,2,4,6}, rows[]{0,0,3}, owners[]{0,0,1,1,2,2}, copies[]{0,1,2};
    const Lines runs{xy,offsets,rows,owners,2,3,6,nullptr};
    int8_t endpoints[]{1,-1,0,-1, 1,-1,0,-1, 1,-1,0,-1};
    std::vector<OperandSide> sides(6);
    for (unsigned k = 0; k < 3; ++k) sides[2*k+1].delta = 1;
    OperandSides labels{sides.data(),const_cast<uint64_t*>(copies),nullptr};
    uint64_t word = UINT64_MAX;
    uint32_t status[]{kRowOk,kRowOk};
    for (int8_t out : {int8_t(0),int8_t(1)}) {
        word = UINT64_MAX;
        status[1] = kRowOk;
        for (unsigned k = 0; k < 3; ++k) {
            endpoints[4*k] = out;
            endpoints[4*k+2] = 1-out;
        }
        endpoint_locations_kernel(3,labels,endpoints,runs,{&word,status,1});
        if (word != (1u << 4 | kInvalidOperand) || status[0] != kRowOk ||
            status[1] != (1u << 8 | kInvalidOperand)) return 94;
    }
    const int8_t valid[]{1,-1,1,-1, -1,-1,0,-1, -1,-1,-1,-1};
    std::copy(valid,valid+12,endpoints);
    word = UINT64_MAX;
    status[1] = kRowOk;
    endpoint_locations_kernel(3,labels,endpoints,runs,{&word,status,1});
    if (word != UINT64_MAX || status[1] != kRowOk || sides[0].line != 1 ||
        sides[2].line != 0 || sides[4].line != kUnknownLocation) return 95;
    sides[0].delta = 1;
    endpoints[0] = 0;
    endpoints[2] = 1;
    endpoint_locations_kernel(3,labels,endpoints,runs,{&word,status,1});
    if (word != UINT64_MAX || status[1] != kRowOk) return 96;
    sides[0].delta = 0;
    unsigned attempts = 0;
    bool failed = true;
    const bool aborted = retry_failed_pairs([&](unsigned round, bool) {
        ++attempts;
        word = UINT64_MAX;
        status[1] = kRowOk;
        endpoints[0] = 0;
        endpoints[2] = round == 0 ? 1 : 0;
        endpoint_locations_kernel(3,labels,endpoints,runs,{&word,status,1});
        failed = status[1] != kRowOk;
        if (failed && (word != (1u << 4 | kInvalidOperand) ||
                       status[1] != (1u << 8 | kInvalidOperand))) std::exit(97);
        return false;
    }, [&] { return failed; });
    if (aborted || failed || attempts != 3 || status[0] != kRowOk) return 99;
    std::cout << "endpoint refusals: conflicting ends preserve row/stage; known/unknown/boundary labels; "
                 "planted first-round conflicts retry to success\n";
}
"""
        self.compile_run("endpoint-conflicts", [
            ("src/device/region_union_operand_sides.cu", "__global__ void endpoint_locations_kernel("),
        ], main, extra)

    def test_decimal_grid_classes(self):
        scales, binades = [], []
        for exponent in range(-295, 309):
            exact = Fraction(10) ** exponent
            binade = exact.numerator.bit_length() - exact.denominator.bit_length()
            if Fraction(2) ** binade > exact:
                binade -= 1
            self.assertTrue(Fraction(2) ** binade <= exact < Fraction(2) ** (binade + 1))
            scales.append(float(exact).hex())
            binades.append(str(binade))
        main = DECIMAL_GRID_MAIN.replace("SCALE_VALUES", ",".join(scales)).replace(
            "BINADE_VALUES", ",".join(binades))
        extra = definition(ROOT / "tests/geometry/overlay_tolerance.hpp", "inline uint64_t bits(")
        self.compile_run("decimal-grid", [
            ("tests/geometry/region_union_snap.cu", "bool decimal_grid_matches("),
        ], main, extra)

    def test_retry_schedule_and_operand_failures(self):
        main = r"""
int main() {
    unsigned checks = 0;
    for (unsigned success = 0; success <= 11; ++success) {
        for (unsigned abort = 0; abort <= 11; ++abort) {
            bool failed = true;
            unsigned visits = 0;
            const bool stopped = retry_failed_pairs([&](unsigned round, bool self) {
                const auto index = visits++;
                if (round != index / 2 || self != bool(index % 2)) std::exit(90);
                if (index == abort) return true;
                if (index == success) failed = false;
                return false;
            }, [&] { return failed; });
            const auto terminal = std::min({success, abort, 10u});
            if (visits != terminal + 1 || stopped != (abort <= success && abort < 11)) return 91;
            if (failed != (abort <= success || success == 11)) return 92;
            ++checks;
        }
    }
    const NodingPrecision precision[]{
        {{1000,10000,100000,1000000,10000000}, 0.1},
        {{1e-12,1e-11,1e-10,1e-9,1e-8}, 1e13},
        {{1e-7,1e-6,1e-5,1e-4,1e-3}, 1e8},
        {{1e-17,1e-16,1e-15,1e-14,1e-13}, 1e18}};
    const uint64_t original_rows[]{3,1};
    for (unsigned round = 0; round <= 5; ++round) {
        double values[2]{};
        attempt_precision_kernel(precision, original_rows, 2, round, values);
        for (unsigned row = 0; row < 2; ++row) {
            const auto& original = precision[original_rows[row]];
            const auto expected = round == 5 ? original.decimal_scale : original.tolerance[round];
            if (std::memcmp(&values[row], &expected, sizeof expected)) return 98;
        }
    }
    const uint32_t a[]{kRowOk, 257, kRowOk, 263};
    const uint32_t b[]{kRowOk, kRowOk, 519, 257};
    uint8_t states[]{2, 2, 2, 2};
    uint32_t status[]{kRowOk, kRowOk, kRowOk, kRowOk};
    mask_self_kernel(a, b, 4, states);
    self_status_kernel(a, b, 4, status);
    const uint8_t expected[]{2, 0, 0, 0};
    const uint32_t errors[]{kRowOk, 257, 519, 263};
    for (unsigned row = 0; row < 4; ++row)
        if (states[row] != expected[row] || status[row] != errors[row]) return 93;
    std::cout << "retry policy: " << checks << " success/abort positions; five pair/self rounds, "
                 "final decimal; A-only/B-only/both self failures retained\n";
}
"""
        extra = "#include <cstdlib>\n" + definition(
            ROOT / "src/geometry/planar_numerics.cuh", "struct NodingPrecision {") + ";\n"
        extra += "template <class Attempt, class Failed>\n" + definition(
            ROOT / "src/device/region_union_paired.cuh", "bool retry_failed_pairs(")
        self.compile_run("retry-policy", [
            ("src/device/region_union_paired.cu", "__global__ void attempt_precision_kernel("),
            ("src/device/region_union_paired.cu", "__global__ void mask_self_kernel("),
            ("src/device/region_union_paired.cu", "__global__ void self_status_kernel("),
        ], main, extra)

    def test_null_original_source_readers(self):
        start, end = PREFIX.index("struct Lines {"), PREFIX.index("\nstruct Failures")
        prefix = PREFIX[:start] + PREFIX[end:]
        extra = "#define __host__\n#define __CUDACC__\n"
        primitive = ROOT / "src/device/segments/primitives.cuh"
        extra += definition(primitive, "__host__ __device__ __forceinline__ uint64_t last_at_most(")
        extra += "\nnamespace segments { template <class KeyOf>\n"
        extra += definition(primitive, "__host__ __device__ __forceinline__ uint64_t first_at_least(")
        extra += "\n}\n"
        for filename, name in [
            ("src/device/region_union_internal.cuh", "struct Lines {"),
            ("src/device/region_union_internal.cuh", "struct Block {"),
            ("src/device/region_union_internal.cuh", "struct Node {"),
            ("src/device/region_union.h", "struct Curves {"),
            ("src/device/region_union.h", "enum class RingRole"),
            ("src/device/region_union.h", "struct OperandLayout {"),
            ("src/device/region_union_rows.cuh", "struct PairSpan {"),
            ("src/device/region_union_rows.cu", "struct CurveRows {"),
            ("src/device/region_union_index.cu", "struct IsSegment {"),
        ]:
            extra += definition(ROOT / filename, name) + ";\n"
        extra += "template <class KeyOf>\n" + definition(
            ROOT / "src/device/region_union_rows.cu", "__device__ uint64_t row_holding(")
        extra += r"""
struct Dim { unsigned x; } blockIdx{0}, threadIdx{0}, blockDim{1}, gridDim{1};
struct Box { double min_x, min_y, max_x, max_y; };
Box relative_box(Point p, double x0, double y0, double x1, double y1) {
    return {x0 - p.x, y0 - p.y, x1 - p.x, y1 - p.y};
}
long long __double_as_longlong(double x) { long long b; std::memcpy(&b, &x, 8); return b; }
unsigned long long atomicAdd(unsigned long long* p, unsigned long long n) {
    const auto old = *p; *p += n; return old;
}
void atomicMax(unsigned long long* p, unsigned long long n) { *p = std::max(*p, n); }
namespace geometry::planar { bool same(Point a, Point b) { return a.x == b.x && a.y == b.y; } }
"""
        extra += definition(ROOT / "src/device/region_union_noding.cu", "__device__ bool real(")
        extra += "\ntemplate <bool kWrite>\n" + definition(
            ROOT / "src/device/region_union_noding.cu", "__global__ void collapsed_kernel(")
        self.compile_run("source-readers", [
            ("src/device/region_union_noding.cu", "__global__ void count_blocks_kernel("),
            ("src/device/region_union_noding.cu", "__global__ void build_blocks_kernel("),
            ("src/device/region_union_index.cu", "__device__ Box segment_box("),
            ("src/device/region_union_index.cu", "__global__ void origins_kernel("),
            ("src/device/region_union_noding.cu", "__global__ void endpoints_kernel("),
            ("src/device/region_union_snap.cu", "__device__ uint64_t magnitude_bits("),
            ("src/device/region_union_snap.cu", "__global__ void extent_kernel("),
            ("src/device/region_union_rows.cu", "__global__ void curve_spans_kernel("),
            ("src/device/region_union_rows.cu", "__global__ void gather_points_kernel("),
            ("src/device/region_union_certify.cu", "__global__ void open_curves_kernel("),
        ], READERS_MAIN, extra, prefix)


if __name__ == "__main__":
    unittest.main()
