// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// EMPTY-member layouts come from the independent SQL captures produced by
// tools/geometry_empty_members_oracle.py. A ringless part is an EMPTY member;
// NULL rows have no parts.
#include "empty_members_fixture.hpp"
#include "row_ordinal_index.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace empty_members_fixture;

// `geometry` holds the layout's bytes and reports its EMPTY members, and so
// does a fill from its storage view, the view staying leased for the fill.
void expect_layout(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const std::vector<Row>& rows,
                   std::uint64_t empty, const std::string& what) {
    const Layout layout(rows);
    const auto source = layout.desc(version(1));
    const auto info = f.info(geometry);
    expect(info.empty_parts == empty, what + ": empty_parts");
    expect(info.family_mask == family_mask(rows), what + ": family_mask");
    Spans spans;
    auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease{};
    check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, f.stream, &view, &lease, &f.diagnostic),
          f.diagnostic);
    (void)f.storage(geometry, &spans);
    expect(spans == host_spans(source), what + ": storage view differs from the layout");
    auto [status, copy] = f.fill(view.geometry);
    check(cugeo_geometry_cuda_device_lease_release(lease, &f.diagnostic), f.diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, what + ": a fill from the storage view is refused");
    Spans copied;
    (void)f.storage(copy.value, &copied);
    const auto copy_info = f.info(copy.value);
    expect(copied == spans && copy_info.empty_parts == empty &&
               copy_info.parts == source.parts && copy_info.rings == source.rings,
           what + ": the filled copy differs");
    std::cout << what << ": rows=" << source.rows << " parts=" << source.parts
              << " empty_parts=" << empty << '\n';
}

// Gathers `selected` rows of `geometry`, whose rows are `rows`, and checks the
// output's parts and empty_parts.
void gather(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const std::vector<Row>& rows,
            const std::vector<std::uint64_t>& selected, const std::string& what) {
    std::uint64_t empty = 0, parts = 0;
    for (const auto row : selected)
        if (row != CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW) {
            empty += empty_members(rows[row]);
            parts += rows[row].members.size();
        }
    CUdeviceptr device{};
    driver(cuMemAlloc(&device, selected.size() * 8), "allocate rows");
    driver(cuMemcpyHtoDAsync(device, selected.data(), selected.size() * 8, f.stream), "upload rows");
    auto selection = descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
    selection.count = selected.size();
    selection.rows = reinterpret_cast<const std::uint64_t*>(device);
    selection.rows_bytes = selected.size() * 8;
    selection.identity.hi = 2;
    selection.identity.lo = 849;
    selection.cuda_context = f.native;
    selection.producer_stream = f.stream;
    selection.device_ordinal = f.ordinal;
    Geometry out;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    const auto status = cugeo_geometry_cuda_geometry_gather_device(f.context, &geometry, 1, &selection, &out.value,
                                                     &stats, &f.diagnostic);
    driver(cuStreamSynchronize(f.stream), "gather");
    cuMemFree(device);
    check(status, f.diagnostic);
    const auto info = f.info(out.value);
    expect(info.parts == parts && info.empty_parts == empty, what + ": gathered empty_parts");
}

void gathered(Fixture& f, cugeo_geometry_cuda_geometry* geometry, const std::vector<Row>& rows,
              const std::string& what) {
    // The rows with EMPTY members in reverse order, a NULL row, the first of
    // them again and the column's NULL row 1.
    std::vector<std::uint64_t> selected;
    for (auto row = rows.size(); row-- > 0;)
        if (empty_members(rows[row])) selected.push_back(row);
    expect(!selected.empty(), what + ": no row has an EMPTY member");
    selected.insert(selected.end(), {CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, selected.front(), 1});
    gather(f, geometry, rows, selected, what);
}

// A MultiPoint row of 300000 members, every third EMPTY, gathered four times
// beside an every-EMPTY row and NULL rows: 1200002 output parts, more than the
// gather's empty-part pass covers with one thread per part at once (4096
// blocks of 256 threads), so its threads stride and its blocks combine.
void many_members(Fixture& f, const std::map<std::string, Row>& cases) {
    Row many;
    many.family = 4;
    many.state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    for (int member = 0; member < 300000; ++member)
        many.members.push_back(member % 3 == 1 ? Member{}
                                               : Member{Sequence{{double(member), 0.0}}});
    const std::vector<Row> rows{many, Row{}, cases.at("multipoint-every")};
    const Layout layout(rows);
    auto [status, filled] = f.fill(layout.desc(version(5)));
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "fill of a row of many members");
    expect(f.info(filled.value).empty_parts == 100002, "many members: filled empty_parts");
    gather(f, filled.value, rows, {0, 2, 0, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, 0, 1, 0}, "many members");
    std::cout << "many members: gathered parts=1200002 empty_parts=400002\n";
}

void admitted(Fixture& f, const std::map<std::string, Row>& cases) {
    const auto& leading = cases.at("multipolygon-first");
    std::vector<Row> uploadable{leading, Row{}}, every{leading, Row{}};
    std::uint64_t upload_empty = empty_members(leading), every_empty = upload_empty;
    for (const auto& [name, row] : cases) {
        every.push_back(row);
        every_empty += empty_members(row);
        if (row.family == 4 || row.family == 5) continue;
        uploadable.push_back(row);
        upload_empty += empty_members(row);
    }
    const Layout upload_layout(uploadable);
    auto [status, uploaded] = f.upload(upload_layout.desc(version(1)));
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, "upload of Point, LineString, Polygon and MultiPolygon cases");
    expect_layout(f, uploaded.value, uploadable, upload_empty, "uploaded");
    gathered(f, uploaded.value, uploadable, "uploaded");
    cugeo_geometry_cuda_index* index{};
    check(row_ordinal_index::prepare(f.context, uploaded.value, &index, nullptr, &f.diagnostic),
          f.diagnostic);
    cugeo_geometry_cuda_index_release(index);
    expect(f.upload(Layout(every).desc(version(1))).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "upload of MultiPoint and MultiLineString rows");
    for (const auto* rows : {&uploadable, &every}) {
        auto [fill_status, filled] = f.fill(Layout(*rows).desc(version(1)));
        expect(fill_status == CUGEO_GEOMETRY_CUDA_SUCCESS, "fill of the cases");
        const bool all = rows == &every;
        expect_layout(f, filled.value, *rows, all ? every_empty : upload_empty,
                      all ? "filled, every family" : "filled");
        if (all) gathered(f, filled.value, every, "filled");
    }
}

void points(Fixture& f) {
    const double nan = std::nan("");
    std::vector<double> coordinates{1, 2, 0, 0, nan, nan, 0, 0};
    std::vector<std::uint8_t> states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY}, dimensions{CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY};
    auto d = descriptor<cugeo_geometry_cuda_geometry_desc>();
    d.kind = CUGEO_GEOMETRY_CUDA_POINT;
    d.rows = d.vertices = states.size();
    d.coordinate_stride_bytes = 32;
    d.coordinates = coordinates.data();
    d.coordinates_bytes = coordinates.size() * sizeof(double);
    d.states = states.data();
    d.dimensions = dimensions.data();
    d.states_bytes = d.dimensions_bytes = d.rows;
    d.identity.hi = 4;
    d.identity.lo = 849;
    d.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    auto [upload_status, uploaded] = f.upload(d);
    auto [fill_status, filled] = f.fill(d);
    expect(upload_status == CUGEO_GEOMETRY_CUDA_SUCCESS && fill_status == CUGEO_GEOMETRY_CUDA_SUCCESS, "Point column refused");
    expect(f.info(uploaded.value).empty_parts == 0 && f.info(filled.value).empty_parts == 0,
           "Point column: empty_parts");
    auto state_3 = states, dimension_4 = dimensions;
    auto nonfinite = coordinates;
    state_3[1] = 3;
    dimension_4[0] = 4;
    nonfinite[0] = nan;
    {
        auto admitted = d;
        admitted.coordinates = nonfinite.data();
        expect(f.upload(admitted).first == CUGEO_GEOMETRY_CUDA_SUCCESS && f.fill(admitted).first == CUGEO_GEOMETRY_CUDA_SUCCESS,
               "a NONEMPTY Point of NaN X refused");
    }
    for (const auto& [what, edit] : std::vector<std::pair<const char*, std::function<void(cugeo_geometry_cuda_geometry_desc&)>>>{
             {"a Point of state 3", [&](cugeo_geometry_cuda_geometry_desc& p) { p.states = state_3.data(); }},
             {"a Point of dimension 4", [&](cugeo_geometry_cuda_geometry_desc& p) { p.dimensions = dimension_4.data(); }}}) {
        auto bad = d;
        edit(bad);
        expect(f.upload(bad).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, std::string("upload of ") + what);
        expect(f.fill(bad).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, std::string("fill of ") + what);
    }
}

void refused(Fixture& f, const std::map<std::string, Row>& cases) {
    const auto at = [&](const char* name) {
        expect(cases.count(name) != 0, std::string("the fixture has no case ") + name);
        return cases.at(name);
    };
    const auto zero_vertex = [&](const char* name) {
        auto row = at(name);
        row.members[1] = {Sequence{}};
        return row;
    };
    const auto ringless = [&](const char* name) {
        auto row = at(name);
        row.members = {Member{}};
        return row;
    };
    const auto stated = [&](const char* name, std::uint8_t state) {
        auto row = at(name);
        row.state = state;
        return row;
    };
    // The hole of the case's second polygon is a closed ring of four vertices.
    const auto hole = [&](auto&& edit) {
        auto row = at("multipolygon-middle");
        edit(row.members[2].at(1));
        return row;
    };
    const auto twice = [&](const char* name, std::size_t member) {
        auto row = at(name);
        auto& sequences = row.members.at(member);
        sequences.push_back(sequences.at(0));
        return row;
    };
    const auto family = [](std::uint8_t value) {
        Row row;
        row.family = value;
        row.state = CUGEO_GEOMETRY_CUDA_EMPTY;
        return row;
    };
    auto open_polygon = at("polygon");
    open_polygon.members.at(0).at(0).back().y += 1;
    auto state_3 = family(3), dimension_4 = at("polygon");
    state_3.state = 3;
    dimension_4.dimension = 4;
    auto two_parts = at("polygon");
    two_parts.members.push_back(two_parts.members.at(0));
    const std::vector<std::pair<const char*, Row>> rows{
        {"a zero-vertex ring", zero_vertex("multipolygon-middle")},
        {"a zero-vertex MultiLineString sequence", zero_vertex("multilinestring-middle")},
        {"a zero-vertex MultiPoint sequence", zero_vertex("multipoint-middle")},
        {"a ring of three vertices", hole([](Sequence& s) { s.erase(s.begin() + 1); })},
        {"a MultiPolygon ring that is not closed", hole([](Sequence& s) { s.back().x += 1; })},
        {"a Polygon ring that is not closed", open_polygon},
        {"a ringless Point part", ringless("point-empty")},
        {"a ringless LineString part", ringless("linestring-empty")},
        {"a ringless Polygon part", ringless("polygon-empty")},
        {"a Polygon row of two parts", two_parts},
        {"a LineString part of two sequences", twice("linestring", 0)},
        {"a MultiPoint part of two sequences", twice("multipoint-first", 1)},
        {"a NONEMPTY MultiPolygon with no vertex", stated("multipolygon-every", CUGEO_GEOMETRY_CUDA_NONEMPTY)},
        {"a NONEMPTY MultiPoint with no vertex", stated("multipoint-every", CUGEO_GEOMETRY_CUDA_NONEMPTY)},
        {"a NONEMPTY Polygon with no part", stated("polygon-empty", CUGEO_GEOMETRY_CUDA_NONEMPTY)},
        {"an EMPTY MultiPolygon with a ring", stated("multipolygon-first", CUGEO_GEOMETRY_CUDA_EMPTY)},
        {"an EMPTY MultiLineString with a sequence", stated("multilinestring-last", CUGEO_GEOMETRY_CUDA_EMPTY)},
        {"a NULL MultiPolygon with ringless parts", stated("multipolygon-every", CUGEO_GEOMETRY_CUDA_NULL)},
        {"a row of family 0", family(0)},
        {"a row of family 7", family(7)},
        {"a row of state 3", state_3},
        {"a row of dimension 4", dimension_4},
    };
    for (const auto& [what, row] : rows) {
        const Layout layout(std::vector<Row>{at("polygon"), row});
        const auto desc = layout.desc(version(3));
        if (row.family != 4 && row.family != 5)
            expect(f.upload(desc).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, std::string("upload of ") + what);
        expect(f.fill(desc).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, std::string("fill of ") + what);
    }
    const Layout valid(std::vector<Row>{at("polygon"), at("multipolygon-middle")});
    const std::vector<std::pair<const char*, std::function<void(Layout&)>>> edits{
        {"row_parts not starting at 0, after a part no row reaches", [](Layout& l) {
             l.part_rings.insert(l.part_rings.begin(), 0);
             for (auto& p : l.row_parts) ++p;
         }},
        {"decreasing part_rings", [](Layout& l) { l.part_rings[2] = 0; }},
        {"ring_coordinates ending short of vertices", [](Layout& l) { l.ring_coordinates.back() -= 1; }},
        {"a NaN X", [](Layout& l) { l.coordinates[4 * 6] = std::nan(""); }},
        {"an infinite Y", [](Layout& l) { l.coordinates[4 * 7 + 1] = INFINITY; }},
    };
    for (const auto& [what, edit] : edits) {
        auto layout = valid;
        edit(layout);
        const auto desc = layout.desc(version(3));
        expect(f.upload(desc).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, std::string("upload of ") + what);
        expect(f.fill(desc).first == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, std::string("fill of ") + what);
    }
    std::cout << "refused: " << rows.size() + edits.size() << " layouts\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        expect(argc == 2, "usage: geometry_empty_members <empty-members-oracle.tsv>");
        driver(cuInit(0), "init");
        const auto cases = read_cases(argv[1]);
        Fixture f;
        admitted(f, cases);
        points(f);
        many_members(f, cases);
        refused(f, cases);
        std::cout << "geometry empty members: ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "geometry empty members: " << error.what() << '\n';
        return 1;
    }
}
