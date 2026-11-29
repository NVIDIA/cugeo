// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ST_Transform (spatial:transform) on the GPU through the public C ABI,
// against the pinned reference's stored answers
// (tests/fixtures/transform_oracle/transform_oracle.inc).

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "fixtures/transform_oracle/transform_causes.inc"
#include "fixtures/transform_oracle/transform_oracle.inc"

#include "coordinate_transforms.hpp"
#include "native_context_state.hpp"
#include "stage_plan/stage_transform_kernels.hpp"

#include <cuda_runtime_api.h>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#if CUGEO_GEOMETRY_CUDF_TEST_WITH_CUGEO_PROJ
#include <cugeo/proj/proj.h>
#include <cugeo/geometry/cudf_interop/runtime/coordinate_operation.hpp>

#include <atomic>
#include <chrono>
#include <latch>
#include <thread>
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace to = transform_oracle;

constexpr std::uint32_t kId = 1;
constexpr std::uint32_t kGeometry = 2;
constexpr std::uint32_t kOutId = 11;
constexpr std::uint32_t kOutGeometry = 12;
// The CRS definitions of the catalog SRIDs the cases resolve, as the Rust
// frontend derives them from spatial_ref_sys (auth_name:auth_srid).
cugeo_geometry_cudf_crs_definition crs(std::int32_t srid, std::string_view definition) {
  return {srid, 0, {reinterpret_cast<std::uint8_t const*>(definition.data()), definition.size()}};
}
cugeo_geometry_cudf_crs_definition const kCatalog[] = {
    crs(2972, "EPSG:2972"),   crs(3313, "EPSG:3313"),   crs(3857, "EPSG:3857"),
    crs(4211, "EPSG:4211"),   crs(4326, "EPSG:4326"),   crs(4489, "EPSG:4489"),
    crs(4613, "EPSG:4613"),   crs(4693, "EPSG:4693"),   crs(5365, "EPSG:5365"),
    crs(6369, "EPSG:6369"),   crs(26918, "EPSG:26918"), crs(32602, "EPSG:32602"),
    crs(32604, "EPSG:32604"), crs(32631, "EPSG:32631"), crs(32636, "EPSG:32636"),
    crs(32646, "EPSG:32646"), crs(32737, "EPSG:32737"), crs(54036, "ESRI:54036")};
// Geographic catalog SRIDs, whose vertices compare in degrees.
bool geographic_srid(std::int32_t srid) { return srid == 4326 || srid == 4693; }
// cugeo-proj's numerical contract: horizontal error against the runtime PROJ.
constexpr double kHorizontalMetres = 1e-6;
constexpr double kEquatorialRadius = 6378137.0;
constexpr double kDegree = 3.14159265358979323846 / 180.0;

ContextResources catalog_resources() {
  ContextResources resources;
  resources.crs_definitions = kCatalog;
  resources.crs_definition_count = std::size(kCatalog);
  return resources;
}

// The decoded family mask of each table (its Read field's type).
std::map<std::string, std::uint32_t> g_families;

to::Table const& table_of(char const* name) {
  for (auto const& table : to::kTables) {
    if (std::string_view{table.name} == name) return table;
  }
  for (auto const& table : to::kCauseTables) {
    if (std::string_view{table.name} == name) return table;
  }
  CHECK(false, "no oracle table %s", name);
  return to::kTables[0];
}

cugeo_geometry_cudf_table* import_rows(Context const& context, to::Table const& table, std::size_t begin,
                         std::size_t end) {
  TableImport import(context, end - begin);
  std::vector<std::optional<std::int64_t>> ids;
  std::vector<char const*> wkb;
  for (auto r = begin; r < end; ++r) {
    ids.emplace_back(table.ids[r]);
    wkb.push_back(table.wkb[r]);
  }
  import.fixed<std::int64_t>(kId, "id", sb::int64(false), ids);
  auto decoded = decode_wkb(context, wkb, CUGEO_GEOMETRY_CUDA_ANY, table.srid);
  if (begin == 0 && end == table.rows) g_families[table.name] = decoded.info.family_mask;
  import.geometry(kGeometry, "geometry", true, decoded, table.srid);
  return import.import(table.name, "rows");
}

void build(StageProgramBuilder& b, to::Case const& c, std::int32_t source) {
  auto const families = g_families.at(c.table);
  auto relation =
      b.read(c.table, "rows",
             {{kId, "id", sb::int64(false)},
              {kGeometry, "geometry", sb::geometry(families, true, true, source)}});
  auto const id_is = [&](std::int64_t value) {
    return sb::compare(b, "core:equal", "int64",
                       {b.field_in(relation, kId), b.literal(sb::int64(false), true,
                                                             static_cast<std::uint64_t>(value))});
  };
  if (c.shape == to::Shape::kFiltered || c.shape == to::Shape::kZeroRows) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const condition =
        c.shape == to::Shape::kFiltered
            ? sb::not_(b, id_is(c.excluded))
            : sb::compare(b, "core:less_than", "int64",
                          {b.field_in(relation, kId), b.literal(sb::int64(false), true, 0)});
    relation = b.filter(relation, condition);
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const geometry = b.field_in(relation, kGeometry);
  auto const target = b.literal(sb::int32(c.target_null), !c.target_null,
                                static_cast<std::uint64_t>(static_cast<std::uint32_t>(c.target)));
  auto const result_srid = c.target_null ? source : c.target;
  auto value = b.call("spatial:transform", "geometry_target_literal", {geometry, target},
                      sb::geometry(families, true, true, result_srid));
  if (c.shape == to::Shape::kCase) {
    auto const null_arm = b.literal(sb::geometry(families, true, true, result_srid), false, 0);
    value = b.call("core:case_when", "searched_geometry",
                   {sb::not_(b, id_is(c.excluded)), value, null_arm},
                   sb::geometry(families, true, true, result_srid));
  }
  auto const project =
      b.project(relation, {b.field_in(relation, kId), value},
                {{kOutId, "id", sb::int64(false)}, {kOutGeometry, "geometry", b.occurrence_type(value)}});
  b.result(project, std::vector<sb::FieldSpec>{
                        {kOutId, "id", sb::int64(false)},
                        {kOutGeometry, "geometry", b.field_type(project, kOutGeometry), 0,
                         CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB}});
}

std::optional<std::string> cell(HostColumn const& column, std::size_t row) {
  CHECK(column.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB, "geometry layout %u", column.layout);
  if (!column.valid(row)) return std::nullopt;
  auto const first = static_cast<std::size_t>(column.offsets.at(row));
  auto const last = static_cast<std::size_t>(column.offsets.at(row + 1));
  return std::string(reinterpret_cast<char const*>(column.chars.data()) + first, last - first);
}

std::string bytes_of(char const* hex) {
  auto const raw = unhex(hex);
  CHECK(raw.has_value(), "oracle hex");
  return {raw->begin(), raw->end()};
}

// Walks two little-endian ISO WKB values in step: headers and counts must be
// equal, and each vertex within kHorizontalMetres.
class WkbPair final {
 public:
  WkbPair(std::string const& got, std::string const& want, bool geographic, std::string label)
      : got_(got), want_(want), geographic_(geographic), label_(std::move(label)) {}

  void geometry() {
    CHECK(byte() == 1, "[%s] byte order", label_.c_str());
    auto const type = count();
    switch (type) {
      case 1: vertex(); break;
      case 2: vertices(); break;
      case 3: rings(); break;
      case 6:
        for (auto parts = count(); parts > 0; --parts) geometry();
        break;
      default: CHECK(false, "[%s] WKB type %u", label_.c_str(), type);
    }
  }
  void finish() const {
    CHECK(at_ == got_.size() && at_ == want_.size(), "[%s] trailing WKB bytes", label_.c_str());
  }

 private:
  std::uint8_t byte() {
    CHECK(at_ < got_.size() && at_ < want_.size() && got_[at_] == want_[at_],
          "[%s] WKB header at byte %zu", label_.c_str(), at_);
    return static_cast<std::uint8_t>(got_[at_++]);
  }
  std::uint32_t count() {
    CHECK(at_ + 4 <= got_.size() && at_ + 4 <= want_.size() &&
              std::memcmp(got_.data() + at_, want_.data() + at_, 4) == 0,
          "[%s] WKB count at byte %zu", label_.c_str(), at_);
    std::uint32_t value{};
    std::memcpy(&value, got_.data() + at_, 4);
    at_ += 4;
    return value;
  }
  void rings() {
    for (auto n = count(); n > 0; --n) vertices();
  }
  void vertices() {
    for (auto n = count(); n > 0; --n) vertex();
  }
  void vertex() {
    CHECK(at_ + 16 <= got_.size() && at_ + 16 <= want_.size(), "[%s] short vertex",
          label_.c_str());
    double got[2]{};
    double want[2]{};
    std::memcpy(got, got_.data() + at_, 16);
    std::memcpy(want, want_.data() + at_, 16);
    at_ += 16;
    if (std::isnan(want[0]) || std::isnan(want[1])) {
      CHECK(std::isnan(got[0]) && std::isnan(got[1]), "[%s] EMPTY vertex", label_.c_str());
      return;
    }
    auto dx = got[0] - want[0];
    auto dy = got[1] - want[1];
    if (geographic_) {
      dx *= kDegree * kEquatorialRadius * std::cos(want[1] * kDegree);
      dy *= kDegree * kEquatorialRadius;
    }
    auto const error = std::hypot(dx, dy);
    CHECK(error <= kHorizontalMetres, "[%s] vertex (%.17g %.17g) is %.3g m from PostGIS's (%.17g %.17g)",
          label_.c_str(), got[0], got[1], error, want[0], want[1]);
    worst = std::max(worst, error);
  }

  std::string const& got_;
  std::string const& want_;
  bool geographic_;
  std::string label_;
  std::size_t at_{};

 public:
  double worst{};
};

double g_worst_metres = 0;

void expect_case(std::string const& label, to::Case const& c, std::int32_t source,
                 Run const& run) {
  ++g_checks;
  if (c.status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    CHECK(run.status == c.status, "[%s] status %d, want %d (%s)", label.c_str(), run.status,
          c.status, run.message.c_str());
    if (c.contains != nullptr) {
      CHECK(run.message.find(c.contains) != std::string::npos,
            "[%s] message \"%s\" lacks PostGIS's \"%s\"", label.c_str(), run.message.c_str(),
            c.contains);
    }
    return;
  }
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", label.c_str(), run.status,
        run.message.c_str());
  auto const& result = *run.result;
  CHECK(result.rows == c.rows && result.columns.size() == 2, "[%s] %llu rows, want %zu",
        label.c_str(), static_cast<unsigned long long>(result.rows), c.rows);
  std::map<std::int64_t, std::optional<std::string>> got;
  for (std::size_t r = 0; r < result.rows; ++r) {
    got.emplace(result.columns[0].integer(r), cell(result.columns[1], r));
  }
  auto const same_srid = !c.target_null && c.target == source;
  auto const geographic = !c.target_null && geographic_srid(c.target);
  for (std::size_t r = 0; r < c.rows; ++r) {
    auto const found = got.find(c.ids[r]);
    CHECK(found != got.end(), "[%s] id %lld missing", label.c_str(),
          static_cast<long long>(c.ids[r]));
    auto const& value = found->second;
    if (c.wkb[r] == nullptr) {
      CHECK(!value.has_value(), "[%s] id %lld: a geometry, want NULL", label.c_str(),
            static_cast<long long>(c.ids[r]));
      continue;
    }
    CHECK(value.has_value(), "[%s] id %lld: NULL, want a geometry", label.c_str(),
          static_cast<long long>(c.ids[r]));
    auto const want = bytes_of(c.wkb[r]);
    if (same_srid) {
      CHECK(*value == want, "[%s] id %lld: same-SRID WKB differs", label.c_str(),
            static_cast<long long>(c.ids[r]));
      continue;
    }
    WkbPair pair(*value, want, geographic, label + " id " + std::to_string(c.ids[r]));
    pair.geometry();
    pair.finish();
    g_worst_metres = std::max(g_worst_metres, pair.worst);
  }
}

struct Inputs final {
  std::map<std::string, cugeo_geometry_cudf_table*> whole;
  std::map<std::string, Chunks> single;
};

// `table` whole and one row per chunk.
void import_table(Context const& context, to::Table const& table, Inputs& inputs) {
  inputs.whole.emplace(table.name, import_rows(context, table, 0, table.rows));
  Chunks chunks;
  chunks.input_id = table.name;
  chunks.total_rows = table.rows;
  std::vector<std::size_t> bounds;
  for (std::size_t row = 0; row <= table.rows; ++row) bounds.push_back(row);
  append_chunks(chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_rows(context, table, first, last);
  });
  inputs.single.emplace(table.name, std::move(chunks));
}

Inputs import_all(Context const& context) {
  Inputs inputs;
  for (auto const& table : to::kTables) import_table(context, table, inputs);
  for (auto const& table : to::kCauseTables) import_table(context, table, inputs);
  return inputs;
}

void release_all(Inputs& inputs) {
  for (auto& [_, table] : inputs.whole) cugeo_geometry_cudf_table_release(table);
  for (auto& [_, chunks] : inputs.single) {
    for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
  }
}

Run run_case(Executor& ex, Inputs& in, to::Case const& c, bool streamed) {
  auto const& table = table_of(c.table);
  StageProgramBuilder b;
  build(b, c, table.srid);
  return ex.run(b, {{c.table, in.whole.at(c.table)}}, streamed ? &in.single.at(c.table) : nullptr);
}

std::size_t prepared_operations(Context const& context) {
  auto const& state =
      *static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state());
  return state.coordinate_transforms().prepared_operations();
}

// Every oracle case, resident and one row per chunk, twice: the second pass
// prepares no operation. An image without cugeo-proj runs no case. The cause
// cases (transform_causes.inc) put a vertex PROJ rejects and one outside a
// narrower cugeo-proj bound in one operation: Web Mercator's pole check and
// its latitude bound, a GRS 1980 UTM source inverse before a WGS 84 UTM target
// that rejects the point, a prepared region before and after its datum
// shift, and PROJ's retry: a per-row choice whose every retried operation
// rejects the row (4211), a row outside the selected operation's fixed region
// (4613), and one whose retry would run an operation cugeo-proj does not
// prepare (5365); and a GRS 1980 UTM target (4489, 6369) that transforms a
// point 10 degrees beyond its zone, whose CUDA northing bound refuses one PROJ
// answers and whose exact Transverse Mercator rejects one past its easting
// limit.
[[maybe_unused]] void cases(Context const& context) {
  Executor ex{context};
  auto inputs = import_all(context);
  for (int pass = 0; pass < 2; ++pass) {
    for (auto const stored : {std::span<to::Case const>{to::kCases},
                              std::span<to::Case const>{to::kCauseCases}}) {
      for (auto const& c : stored) {
        auto const source = table_of(c.table).srid;
        expect_case(std::string{c.name} + " resident", c, source, run_case(ex, inputs, c, false));
        expect_case(std::string{c.name} + " one row per chunk", c, source,
                    run_case(ex, inputs, c, true));
      }
    }
    // 4326->32631, 32631->4326, 4326->3857, 3857->4326, 32631->3857,
    // 4326->32646, 26918->4326, 4326->4693, 4693->4326, 2972->32636,
    // 3313->32737, 4211->32602, 4613->32604, 5365->32631, 54036->4489 and
    // 54036->6369.
    ++g_checks;
    CHECK(prepared_operations(context) == 16, "pass %d: %zu prepared operations, want 16", pass,
          prepared_operations(context));
  }
  // A second context prepares its own operation; the first keeps its 16.
  {
    Context other{catalog_resources()};
    Executor other_ex{other};
    auto other_inputs = import_all(other);
    auto const& c = to::kCases[0];
    expect_case("second context", c, table_of(c.table).srid,
                run_case(other_ex, other_inputs, c, false));
    ++g_checks;
    CHECK(prepared_operations(other) == 1 && prepared_operations(context) == 16,
          "second context: %zu and %zu prepared operations", prepared_operations(other),
          prepared_operations(context));
    release_all(other_inputs);
  }
  release_all(inputs);
}

#if CUGEO_GEOMETRY_CUDF_TEST_WITH_CUGEO_PROJ
// contracts/expressions.md: a loaded cugeo-proj library whose ABI is not the
// built one is CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH before any operation is prepared, so no
// row outcome is read from it. With the matching library, a case that
// transforms and the Web Mercator bound case keep their stored outcomes; with
// a mismatched one (a loader substitution of an older library), both are
// CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, whatever their rows.
to::Case const& stored_case(std::string_view name);

[[maybe_unused]] void producer_abi(Context const& context) {
  Executor ex{context};
  auto inputs = import_all(context);
  auto const loaded = cugeo_proj_abi_version();
  bool const matching = loaded == CUGEO_PROJ_ABI_VERSION;
  std::printf("producer ABI: loaded %u, built %u\n", loaded, CUGEO_PROJ_ABI_VERSION);
  for (auto const* name : {"4326_to_3857", "mercator_implementation_bound"}) {
    auto const& c = stored_case(name);
    for (bool const streamed : {false, true}) {
      auto const run = run_case(ex, inputs, c, streamed);
      auto const label = std::string{name} + (streamed ? " one row per chunk" : " resident");
      if (matching) {
        expect_case(label, c, table_of(c.table).srid, run);
        continue;
      }
      ++g_checks;
      CHECK(run.status == CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH && !run.result.has_value() &&
                run.message.find("cugeo-proj ABI") != std::string::npos,
            "[%s] loaded ABI %u: status %d (%s), want CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH", label.c_str(),
            loaded, run.status, run.message.c_str());
    }
  }
  release_all(inputs);
}
#endif

// stage_transform_kernels.hpp rows_with_values and vertex_value_bits,
// against a model that walks the storage's offsets forward: a row is flagged
// exactly when one of its vertices has a value among the codes, and the
// union holds the value of every vertex outside the excluded rows. Region
// storage of 7 rows (flags in two 4-byte
// words): a row with one failing vertex among three, an EMPTY row, a row of
// 600 failing vertices in two rings, a nonfailing two-vertex row, a row of
// two parts (two failing vertices, then an empty ring and a numerically
// failed vertex), a NULL row, and a row mixing NULL input, failing and ok
// vertices; Point storage of 9 rows, one vertex each; storage without
// vertices; one row of 100000 vertices, every other one failing; Point
// storage of bytes from 31 up (35 = 3 + 32, 0x83, 31) beside an
// out-of-domain one, which must not alias a known value. Each runs
// twice, so a fresh result reads no earlier flag, and allocates exactly its
// row flags in whole 4-byte words (stage_transform_kernels.hpp): no scratch
// grows with the vertices. The union runs over every vertex and outside the
// rows flagged for the out-of-domain status.
struct StatusRows final {
  char const* name;
  cugeo_geometry_cuda_geometry_kind kind;
  std::vector<std::uint64_t> row_parts;
  std::vector<std::uint64_t> part_rings;
  std::vector<std::uint64_t> ring_coordinates;
  std::vector<std::uint8_t> status;
};

// The row of each vertex, walking the offsets forward.
std::vector<std::size_t> modelled_vertex_rows(StatusRows const& s) {
  if (s.kind == CUGEO_GEOMETRY_CUDA_POINT) {
    std::vector<std::size_t> rows(s.status.size());
    for (std::size_t v = 0; v < rows.size(); ++v) rows[v] = v;
    return rows;
  }
  std::vector<std::size_t> rows(s.status.size());
  for (std::size_t r = 0; r + 1 < s.row_parts.size(); ++r) {
    for (auto p = s.row_parts[r]; p < s.row_parts[r + 1]; ++p) {
      for (auto g = s.part_rings[p]; g < s.part_rings[p + 1]; ++g) {
        for (auto v = s.ring_coordinates[g]; v < s.ring_coordinates[g + 1]; ++v) rows[v] = r;
      }
    }
  }
  return rows;
}

// A value's bit in a 32-bit union: bit 31 for every value from 31.
std::uint32_t modelled_bit(std::uint8_t value) { return value < 31 ? 1u << value : 1u << 31; }

std::vector<std::uint8_t> modelled_rows(StatusRows const& s, std::uint32_t codes) {
  auto const vertex_rows = modelled_vertex_rows(s);
  std::vector<std::uint8_t> rows(s.kind == CUGEO_GEOMETRY_CUDA_POINT ? s.status.size()
                                                       : s.row_parts.size() - 1,
                                 0);
  for (std::size_t v = 0; v < s.status.size(); ++v) {
    if ((codes & modelled_bit(s.status[v])) != 0) rows[vertex_rows[v]] = 1;
  }
  return rows;
}

std::uint32_t modelled_bits(StatusRows const& s, std::vector<std::uint8_t> const& excluded) {
  auto const vertex_rows = modelled_vertex_rows(s);
  std::uint32_t bits = 0;
  for (std::size_t v = 0; v < s.status.size(); ++v) {
    if (excluded.empty() || excluded[vertex_rows[v]] == 0) bits |= modelled_bit(s.status[v]);
  }
  return bits;
}

// A device copy of `host`, ordered before later work on `stream`.
template <class T>
T* device_copy(std::vector<T> const& host, cudaStream_t stream) {
  if (host.empty()) return nullptr;
  T* device{};
  CHECK(cudaMalloc(&device, host.size() * sizeof(T)) == cudaSuccess, "cudaMalloc");
  CHECK(cudaMemcpyAsync(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice,
                        stream) == cudaSuccess,
        "cudaMemcpyAsync");
  return device;
}

void status_rows() {
  using cugeo::geometry::cudf::detail::kProjRowNullInput;
  using cugeo::geometry::cudf::detail::kProjRowNumericalFailure;
  using cugeo::geometry::cudf::detail::kProjRowOk;
  using cugeo::geometry::cudf::detail::kProjRowOutOfDomain;
  constexpr auto kOk = kProjRowOk;
  constexpr auto kOut = kProjRowOutOfDomain;
  std::vector<std::uint8_t> region_status{kOk, kOut, kOk};          // row 0
  region_status.insert(region_status.end(), 600, kOut);              // row 2
  region_status.insert(region_status.end(), {kOk, kOk});             // row 3
  region_status.insert(region_status.end(), {kOut, kOut, kProjRowNumericalFailure});  // row 4
  region_status.insert(region_status.end(), {kProjRowNullInput, kOut, kOk, kOut});    // row 6
  StatusRows const storages[] = {
      {"region", CUGEO_GEOMETRY_CUDA_REGION,
       // rows 0..6: parts [0,1) [1,1) [1,2) [2,3) [3,5) [5,5) [5,6)
       {0, 1, 1, 2, 3, 5, 5, 6},
       // parts 0..5: rings [0,1) [1,3) [3,4) [4,5) [5,7) [7,8)
       {0, 1, 3, 4, 5, 7, 8},
       // rings 0..7: 3, 300, 300, 2, 2, 0, 1, 4 vertices
       {0, 3, 303, 603, 605, 607, 607, 608, 612},
       region_status},
      {"point", CUGEO_GEOMETRY_CUDA_POINT, {}, {}, {},
       {kOk, kOut, kOut, kProjRowNullInput, kOk, kOut, kProjRowNumericalFailure, kOk, kOut}},
      {"no vertices", CUGEO_GEOMETRY_CUDA_REGION, {0, 0, 0, 0}, {0}, {0}, {}},
      {"out of range", CUGEO_GEOMETRY_CUDA_POINT, {}, {}, {}, {35, 0x83, 31, kOut}},
      {"one row", CUGEO_GEOMETRY_CUDA_REGION, {0, 1}, {0, 1}, {0, 100000}, [=] {
         std::vector<std::uint8_t> status(100000, kOk);
         for (std::size_t v = 1; v < status.size(); v += 2) status[v] = kOut;
         return status;
       }()},
  };
  std::size_t allocated = 0;
  rmm::mr::callback_memory_resource resource{
      [&](std::size_t bytes, ::cuda::stream_ref stream, void*) -> void* {
        allocated += bytes;
        return rmm::mr::cuda_memory_resource{}.allocate(stream, bytes, 256);
      },
      [](void* pointer, std::size_t bytes, ::cuda::stream_ref stream, void*) {
        rmm::mr::cuda_memory_resource{}.deallocate(stream, pointer, bytes, 256);
      }};
  cudaStream_t stream{};
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream");
  for (auto const& s : storages) {
    auto desc = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
    desc.kind = s.kind;
    desc.rows = s.kind == CUGEO_GEOMETRY_CUDA_POINT ? s.status.size() : s.row_parts.size() - 1;
    desc.parts = s.part_rings.empty() ? 0 : s.part_rings.size() - 1;
    desc.rings = s.ring_coordinates.empty() ? 0 : s.ring_coordinates.size() - 1;
    desc.vertices = s.status.size();
    auto* const row_parts = device_copy(s.row_parts, stream);
    auto* const part_rings = device_copy(s.part_rings, stream);
    auto* const ring_coordinates = device_copy(s.ring_coordinates, stream);
    auto* const status = device_copy(s.status, stream);
    desc.row_parts = row_parts;
    desc.part_rings = part_rings;
    desc.ring_coordinates = ring_coordinates;
    std::uint32_t const out = 1u << kOut;
    std::uint32_t const numerical = 1u << kProjRowNumericalFailure;
    if (std::string_view{s.name} == "out of range") {
      std::vector<std::uint8_t> const only_last{0, 0, 0, 1};
      ++g_checks;
      CHECK(modelled_rows(s, out) == only_last && modelled_bits(s, {}) == ((1u << 31) | out),
            "[out of range] bytes from 31 up alias a known value in the model");
    }
    for (auto const code : {out, numerical, out | numerical}) {
      auto const want = modelled_rows(s, code);
      for (int pass = 0; pass < 2; ++pass) {
        allocated = 0;
        auto const flags = cugeo::geometry::cudf::detail::stage::rows_with_values(
            desc, status, code, ::cuda::stream_ref{stream}, resource);
        std::vector<std::uint8_t> got(static_cast<std::size_t>(flags->size()));
        CHECK(cudaMemcpyAsync(got.data(), flags->view().head(), got.size(),
                              cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                  cudaStreamSynchronize(stream) == cudaSuccess,
              "read flags");
        ++g_checks;
        CHECK(flags->type().id() == ::cudf::type_id::BOOL8 && !flags->nullable() && got == want,
              "[%s, codes %#x, pass %d] rows flagged differ from the model", s.name, code, pass);
        ++g_checks;
        CHECK(allocated == (want.size() + 3) / 4 * 4,
              "[%s, codes %#x, pass %d] %zu bytes allocated for %zu rows and %zu vertices", s.name,
              code, pass, allocated, want.size(), s.status.size());
        if (code != out || pass != 0) continue;
        std::uint32_t* found{};
        CHECK(cudaMalloc(&found, 2 * sizeof(std::uint32_t)) == cudaSuccess &&
                  cudaMemsetAsync(found, 0, 2 * sizeof(std::uint32_t), stream) == cudaSuccess,
              "found words");
        cugeo::geometry::cudf::detail::stage::vertex_value_bits(desc, status, nullptr, found,
                                                       ::cuda::stream_ref{stream});
        cugeo::geometry::cudf::detail::stage::vertex_value_bits(
            desc, status, flags->view().data<std::uint8_t>(), found + 1, ::cuda::stream_ref{stream});
        std::uint32_t bits[2]{};
        CHECK(cudaMemcpyAsync(bits, found, sizeof(bits), cudaMemcpyDeviceToHost, stream) ==
                      cudaSuccess &&
                  cudaStreamSynchronize(stream) == cudaSuccess && cudaFree(found) == cudaSuccess,
              "read union");
        ++g_checks;
        CHECK(bits[0] == modelled_bits(s, {}) && bits[1] == modelled_bits(s, want),
              "[%s] unions %#x and %#x outside flagged rows differ from the model %#x and %#x",
              s.name, bits[0], bits[1], modelled_bits(s, {}), modelled_bits(s, want));
      }
    }
    for (void* pointer : {static_cast<void*>(row_parts), static_cast<void*>(part_rings),
                          static_cast<void*>(ring_coordinates), static_cast<void*>(status)}) {
      CHECK(cudaFree(pointer) == cudaSuccess, "cudaFree");
    }
  }
  CHECK(cudaStreamDestroy(stream) == cudaSuccess, "stream");
}

to::Case const& stored_case(std::string_view name) {
  for (auto const& c : to::kCases) {
    if (name == c.name) return c;
  }
  for (auto const& c : to::kCauseCases) {
    if (name == c.name) return c;
  }
  CHECK(false, "no oracle case %.*s", static_cast<int>(name.size()), name.data());
  return to::kCases[0];
}

// The rows of the stored case `answers` whose ids `ids` lists, as a case of
// its own; or, with `error` set, the stored case `error`'s error.
struct Expected final {
  std::string name;
  std::vector<std::int64_t> ids;
  std::vector<char const*> wkb;
  to::Case stored{};

  [[nodiscard]] to::Case as_case() const {
    auto c = stored;
    c.name = name.c_str();
    if (c.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      c.rows = ids.size();
      c.ids = ids.data();
      c.wkb = wkb.data();
    }
    return c;
  }
};
Expected expected_rows(std::string name, std::string_view answers,
                       std::vector<std::int64_t> const& ids) {
  auto const& stored = stored_case(answers);
  Expected e{std::move(name), {}, {}, stored};
  for (auto const id : ids) {
    std::size_t r = 0;
    while (r < stored.rows && stored.ids[r] != id) ++r;
    CHECK(r < stored.rows, "[%s] case %s has no id %lld", e.name.c_str(), stored.name,
          static_cast<long long>(id));
    e.ids.push_back(id);
    e.wkb.push_back(stored.wkb[r]);
  }
  return e;
}
Expected expected_error(std::string name, std::string_view error) {
  auto const& stored = stored_case(error);
  CHECK(stored.status != CUGEO_GEOMETRY_CUDF_SUCCESS, "case %s stores no error", stored.name);
  return Expected{std::move(name), {}, {}, stored};
}

enum class Keep : std::uint8_t { kFirstById, kLastById, kAny };

// READ t -> PROJECT (id, ST_Transform(geometry, target)) -> ORDER BY id
// (ascending or descending) LIMIT n as a TOP_K, or a bare LIMIT n.
void build_limited(StageProgramBuilder& b, to::Table const& table, std::int32_t target,
                   Keep keep, std::uint64_t limit) {
  auto const families = g_families.at(table.name);
  auto const relation =
      b.read(table.name, "rows",
             {{kId, "id", sb::int64(false)},
              {kGeometry, "geometry", sb::geometry(families, true, true, table.srid)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const value = b.call(
      "spatial:transform", "geometry_target_literal",
      {b.field_in(relation, kGeometry),
       b.literal(sb::int32(false), true, static_cast<std::uint64_t>(static_cast<std::uint32_t>(target)))},
      sb::geometry(families, true, true, target));
  auto const projected =
      b.project(relation, {b.field_in(relation, kId), value},
                {{kOutId, "id", sb::int64(false)}, {kOutGeometry, "geometry", b.occurrence_type(value)}});
  std::uint64_t limited{};
  if (keep == Keep::kAny) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    limited = b.limit(projected, limit);
  } else {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    limited = b.top_k(projected, {{b.field_in(projected, kOutId), keep == Keep::kLastById, false}},
                      limit);
  }
  b.result(limited, std::vector<sb::FieldSpec>{
                        {kOutId, "id", sb::int64(false)},
                        {kOutGeometry, "geometry", b.field_type(limited, kOutGeometry), 0,
                         CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB}});
}

// READ t -> FILTER id <> excluded AND ST_Transform(geometry, target) IS NOT
// NULL -> PROJECT (id, ST_Transform(geometry, target)).
void build_absorbed(StageProgramBuilder& b, to::Table const& table, std::int32_t target,
                    std::int64_t excluded) {
  auto const families = g_families.at(table.name);
  auto const relation =
      b.read(table.name, "rows",
             {{kId, "id", sb::int64(false)},
              {kGeometry, "geometry", sb::geometry(families, true, true, table.srid)}});
  auto const transformed = [&](std::uint64_t rows) {
    return b.call("spatial:transform", "geometry_target_literal",
                  {b.field_in(rows, kGeometry),
                   b.literal(sb::int32(false), true,
                             static_cast<std::uint64_t>(static_cast<std::uint32_t>(target)))},
                  sb::geometry(families, true, true, target));
  };
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const other =
      sb::not_(b, sb::compare(b, "core:equal", "int64",
                              {b.field_in(relation, kId),
                               b.literal(sb::int64(false), true,
                                         static_cast<std::uint64_t>(excluded))}));
  auto const filtered =
      b.filter(relation, sb::and_(b, other, sb::not_(b, sb::is_null(b, transformed(relation)))));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const value = transformed(filtered);
  auto const projected =
      b.project(filtered, {b.field_in(filtered, kId), value},
                {{kOutId, "id", sb::int64(false)}, {kOutGeometry, "geometry", b.occurrence_type(value)}});
  b.result(projected, std::vector<sb::FieldSpec>{
                          {kOutId, "id", sb::int64(false)},
                          {kOutGeometry, "geometry", b.field_type(projected, kOutGeometry), 0,
                           CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB}});
}

// contracts/limit.md and expressions.md: CUGEO_GEOMETRY_CUDF_TRANSFORM_SRID and
// CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE are row errors, raised only where the result
// depends on the row. A LIMIT that discards the failing row, or an AND whose
// other operand rejects it, raises nothing; one that keeps or evaluates it
// raises the stored reference error. Over geo4326_domain (id 2 outside PROJ's
// domain), geo0 (SRID 0: a Point, then NULL) and geo0_empty (SRID 0: EMPTY,
// then NULL); resident and one row per chunk.
[[maybe_unused]] void demand(Context const& context) {
  Executor ex{context};
  auto inputs = import_all(context);
  struct Limited final {
    char const* table;
    std::int32_t target;
    Keep keep;
    std::uint64_t limit;
    Expected expected;
  };
  Limited const limited[] = {
      {"geo4326_domain", 32631, Keep::kFirstById, 1,
       expected_rows("domain first by id", "domain_case_unselected", {1})},
      {"geo4326_domain", 32631, Keep::kLastById, 1,
       expected_rows("domain last by id", "domain_case_unselected", {4})},
      {"geo4326_domain", 32631, Keep::kFirstById, 2,
       expected_error("domain first two by id", "domain_project")},
      {"geo0", 4326, Keep::kLastById, 1,
       expected_rows("source 0, NULL row kept", "source_zero_case_unselected", {2})},
      {"geo0", 4326, Keep::kFirstById, 1, expected_error("source 0, Point kept", "source_zero")},
      {"geo0_empty", 4326, Keep::kFirstById, 1,
       expected_error("source 0, EMPTY kept", "source_zero_empty")},
      {"geo0", 0, Keep::kFirstById, 1,
       expected_error("target 0 before source 0", "target_zero_source_zero")},
  };
  for (auto const& l : limited) {
    auto const& table = table_of(l.table);
    for (bool const streamed : {false, true}) {
      StageProgramBuilder b;
      build_limited(b, table, l.target, l.keep, l.limit);
      auto const run = ex.run(b, {{table.name, inputs.whole.at(table.name)}},
                              streamed ? &inputs.single.at(table.name) : nullptr);
      expect_case(l.expected.name + (streamed ? " one row per chunk" : " resident"), l.expected.as_case(),
                  table.srid, run);
    }
  }
  // A bare LIMIT 1 keeps a row the engine chooses: a row other than id 2,
  // with its stored answer.
  {
    auto const& table = table_of("geo4326_domain");
    StageProgramBuilder b;
    build_limited(b, table, 32631, Keep::kAny, 1);
    auto const run = ex.run(b, {{table.name, inputs.whole.at(table.name)}}, nullptr);
    ++g_checks;
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result->rows == 1, "[domain LIMIT 1] status %d %s",
          run.status, run.message.c_str());
    auto const id = run.result->columns[0].integer(0);
    CHECK(id != 2, "[domain LIMIT 1] kept id 2 without raising");
    expect_case("domain LIMIT 1", expected_rows("domain LIMIT 1", "domain_case_unselected", {id}).as_case(),
                table.srid, run);
  }
  struct Absorbed final {
    std::int64_t excluded;
    Expected expected;
  };
  Absorbed const absorbed[] = {
      {2, expected_rows("AND rejects id 2", "domain_case_unselected", {1, 4})},
      {3, expected_error("AND evaluates id 2", "domain_project")},
  };
  for (auto const& a : absorbed) {
    auto const& table = table_of("geo4326_domain");
    for (bool const streamed : {false, true}) {
      StageProgramBuilder b;
      build_absorbed(b, table, 32631, a.excluded);
      auto const run = ex.run(b, {{table.name, inputs.whole.at(table.name)}},
                              streamed ? &inputs.single.at(table.name) : nullptr);
      expect_case(a.expected.name + (streamed ? " one row per chunk" : " resident"), a.expected.as_case(),
                  table.srid, run);
    }
  }
  // Many failing vertices in one row: geo4326_domain's Point (id 1), a
  // LINESTRING of 600 vertices all outside the domain (id 2) and NULL (id 3).
  // Discarded or rejected, id 2 raises nothing; kept, it raises the error
  // the reference stores for a coordinate outside the domain.
  static std::string const line = [] {
    std::string bytes{"\x01\x02\0\0\0", 5};
    auto const append = [&](auto value) {
      bytes.append(reinterpret_cast<char const*>(&value), sizeof(value));
    };
    append(std::uint32_t{600});
    for (int i = 0; i < 600; ++i) {
      append(1000.0 + i);
      append(1000.0);
    }
    std::string hex;
    for (auto const c : bytes) {
      static constexpr char kDigits[] = "0123456789abcdef";
      hex += kDigits[static_cast<unsigned char>(c) >> 4];
      hex += kDigits[static_cast<unsigned char>(c) & 15];
    }
    return hex;
  }();
  static constexpr std::int64_t kMultiIds[] = {1, 2, 3};
  static char const* const kMultiWkb[] = {table_of("geo4326_domain").wkb[0], line.c_str(), nullptr};
  to::Table const multi{"geo4326_multi", 4326, std::size(kMultiIds), kMultiIds, kMultiWkb};
  import_table(context, multi, inputs);
  Limited const many[] = {
      {multi.name, 32631, Keep::kFirstById, 1,
       expected_rows("600 failing vertices discarded", "domain_case_unselected", {1})},
      {multi.name, 32631, Keep::kLastById, 1,
       expected_rows("600 failing vertices, NULL kept", "domain_case_unselected", {3})},
      {multi.name, 32631, Keep::kFirstById, 2,
       expected_error("600 failing vertices kept", "domain_project")},
  };
  for (auto const& l : many) {
    for (bool const streamed : {false, true}) {
      StageProgramBuilder b;
      build_limited(b, multi, l.target, l.keep, l.limit);
      auto const run = ex.run(b, {{multi.name, inputs.whole.at(multi.name)}},
                              streamed ? &inputs.single.at(multi.name) : nullptr);
      expect_case(l.expected.name + (streamed ? " one row per chunk" : " resident"),
                  l.expected.as_case(), multi.srid, run);
    }
  }
  for (bool const streamed : {false, true}) {
    StageProgramBuilder b;
    build_absorbed(b, multi, 32631, 2);
    auto const run = ex.run(b, {{multi.name, inputs.whole.at(multi.name)}},
                            streamed ? &inputs.single.at(multi.name) : nullptr);
    expect_case(std::string{"AND rejects 600 failing vertices"} +
                    (streamed ? " one row per chunk" : " resident"),
                expected_rows("", "domain_case_unselected", {1}).as_case(), multi.srid, run);
  }
  // A row with a vertex PROJ rejects raises the coordinate error whatever its
  // other vertices' outcomes. The stored Web Mercator MultiPolygon (id 86)
  // has vertices at latitude 90.1, which PROJ rejects, and at 89.5, outside
  // cugeo-proj's bound; the stored Point (id 92) transforms. Discarded or
  // rejected, id 86 raises nothing, its bounded vertices included; kept or
  // evaluated, it raises the reference's error.
  auto const& pole = table_of("mercator_pole_multipolygon_input");
  auto const& interior = table_of("mercator_interior_input");
  CHECK(pole.ids[0] == 86 && interior.ids[0] == 92, "stored Web Mercator rows");
  static char const* const kMixedWkb[] = {pole.wkb[0], interior.wkb[0]};
  static constexpr std::int64_t kMixedIds[] = {86, 92};
  to::Table const mixed{"mercator_mixed", 4326, std::size(kMixedIds), kMixedIds, kMixedWkb};
  import_table(context, mixed, inputs);
  Limited const mixed_limited[] = {
      {mixed.name, 3857, Keep::kLastById, 1,
       expected_rows("pole MultiPolygon discarded", "mercator_interior", {92})},
      {mixed.name, 3857, Keep::kFirstById, 1,
       expected_error("pole MultiPolygon kept", "mercator_pole_multipolygon")},
  };
  for (auto const& l : mixed_limited) {
    for (bool const streamed : {false, true}) {
      StageProgramBuilder b;
      build_limited(b, mixed, l.target, l.keep, l.limit);
      auto const run = ex.run(b, {{mixed.name, inputs.whole.at(mixed.name)}},
                              streamed ? &inputs.single.at(mixed.name) : nullptr);
      expect_case(l.expected.name + (streamed ? " one row per chunk" : " resident"),
                  l.expected.as_case(), mixed.srid, run);
    }
  }
  Absorbed const mixed_absorbed[] = {
      {86, expected_rows("AND rejects the pole MultiPolygon", "mercator_interior", {92})},
      {92, expected_error("AND evaluates the pole MultiPolygon", "mercator_pole_multipolygon")},
  };
  for (auto const& a : mixed_absorbed) {
    for (bool const streamed : {false, true}) {
      StageProgramBuilder b;
      build_absorbed(b, mixed, 3857, a.excluded);
      auto const run = ex.run(b, {{mixed.name, inputs.whole.at(mixed.name)}},
                              streamed ? &inputs.single.at(mixed.name) : nullptr);
      expect_case(a.expected.name + (streamed ? " one row per chunk" : " resident"),
                  a.expected.as_case(), mixed.srid, run);
    }
  }
  release_all(inputs);
}

// A GeometryCollection row keeps its column in WKB storage, whose
// coordinates ST_Transform does not rewrite: a demanded nonempty row refuses
// the query as CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE (contracts/expressions.md), a capability
// gap where the reference answers. GEOMETRYCOLLECTION(POINT(3 45)) and a NULL row.
[[maybe_unused]] void wkb_storage(Context const& context) {
  static constexpr std::int64_t kIds[] = {1, 2};
  static char const* const kWkb[] = {
      "010700000001000000010100000000000000000008400000000000804640", nullptr};
  to::Table const table{"geo4326_collection", 4326, std::size(kIds), kIds, kWkb};
  auto* const imported = import_rows(context, table, 0, table.rows);
  to::Case const c{"collection_to_32631", table.name, false, 32631, to::Shape::kProject, 0,
                   0, nullptr, nullptr, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, nullptr, nullptr, nullptr};
  StageProgramBuilder b;
  build(b, c, table.srid);
  Executor ex{context};
  auto const run = ex.run(b, {{table.name, imported}}, nullptr);
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && !run.result.has_value(),
        "[%s] status %d %s, want CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE", c.name, run.status, run.message.c_str());
  cugeo_geometry_cudf_table_release(imported);
}

#if CUGEO_GEOMETRY_CUDF_TEST_WITH_CUGEO_PROJ
// coordinate_operation_cache::get's contract (cudf-interop
// runtime/coordinate_operation.hpp): a later call for a prepared pair and
// context allocates nothing, and calls that miss at once prepare it once and
// share its operation. Preparation allocates from the caller's resource, so
// the allocations the resource serves count preparations. The first
// allocation is held back so that every thread misses before any
// preparation finishes.
void cache_preparation() {
  CUdevice device{};
  cuda_check(cuDeviceGet(&device, 0));
  CUcontext primary{};
  cuda_check(cuDevicePrimaryCtxRetain(&primary, device));
  cuda_check(cuCtxSetCurrent(primary));
  CUstream raw{};
  cuda_check(cuStreamCreate(&raw, CU_STREAM_NON_BLOCKING));
  std::atomic<std::uint64_t> allocations{0};
  std::atomic<bool> hold{false};
  rmm::mr::callback_memory_resource resource{
      [&](std::size_t bytes, ::cuda::stream_ref stream, void*) -> void* {
        if (hold.exchange(false)) std::this_thread::sleep_for(std::chrono::milliseconds(200));
        allocations.fetch_add(1);
        return rmm::mr::cuda_memory_resource{}.allocate(stream, bytes, 256);
      },
      [](void* pointer, std::size_t bytes, ::cuda::stream_ref stream, void*) {
        rmm::mr::cuda_memory_resource{}.deallocate(stream, pointer, bytes, 256);
      }};
  cugeo::geometry::cudf_interop::coordinate_operation_memory const memory{
      primary, ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(raw)}, resource};
  std::uint64_t one_preparation{};
  {
    cugeo::geometry::cudf_interop::coordinate_operation_cache cache;
    auto const first = cache.get("EPSG:4326", "EPSG:32631", memory);
    one_preparation = allocations.load();
    ++g_checks;
    CHECK(one_preparation != 0, "a preparation took no memory from the resource");
    auto const again = cache.get("EPSG:4326", "EPSG:32631", memory);
    ++g_checks;
    CHECK(again == first && allocations.load() == one_preparation,
          "a cache hit allocated %llu times or returned another operation",
          static_cast<unsigned long long>(allocations.load() - one_preparation));
    cache.clear();
  }
  {
    constexpr int kThreads = 8;
    allocations.store(0);
    hold.store(true);
    cugeo::geometry::cudf_interop::coordinate_operation_cache cache;
    std::latch start{kThreads};
    std::vector<std::shared_ptr<cugeo::geometry::cudf_interop::coordinate_operation const>> got(kThreads);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t] {
        cuda_check(cuCtxSetCurrent(primary));
        start.arrive_and_wait();
        got[t] = cache.get("EPSG:4326", "EPSG:32631", memory);
      });
    }
    for (auto& thread : threads) thread.join();
    ++g_checks;
    CHECK(allocations.load() == one_preparation,
          "%d concurrent misses allocated %llu times, one preparation %llu", kThreads,
          static_cast<unsigned long long>(allocations.load()),
          static_cast<unsigned long long>(one_preparation));
    for (auto const& operation : got) {
      CHECK(operation != nullptr && operation == got[0],
            "concurrent misses returned different operations");
    }
    cache.clear();
  }
  cuda_check(cuStreamSynchronize(raw));
  cuda_check(cuStreamDestroy(raw));
  cuda_check(cuDevicePrimaryCtxRelease(device));
}
#endif

// Compile alone decides the refusal: no input is read.
void expect_refused(Context const& context, char const* label) {
  Executor ex{context};
  auto inputs = import_all(context);
  auto const& c = to::kCases[0];
  auto const run = run_case(ex, inputs, c, false);
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && !run.result.has_value(),
        "[%s] status %d %s, want CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE", label, run.status, run.message.c_str());
  release_all(inputs);
}

// cugeo_geometry_cudf_context_desc.crs_definitions: null with count 0, or count records in
// strictly ascending srid order, each reserved0 zero (CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO
// otherwise) and every SRID below 999000, with definition bytes present when
// their size is nonzero (CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT otherwise). No context is
// created for a refused catalog.
constexpr char kEpsg4326[] = "EPSG:4326";

void catalog_validation() {
  auto const definition = [](std::int32_t srid, std::uint32_t reserved0 = 0,
                             char const* data = kEpsg4326,
                             std::uint64_t size = sizeof(kEpsg4326) - 1) {
    return cugeo_geometry_cudf_crs_definition{srid, reserved0,
                                {reinterpret_cast<std::uint8_t const*>(data), size}};
  };
  struct Violation final {
    char const* name;
    std::vector<cugeo_geometry_cudf_crs_definition> records;
    std::uint64_t count;
    bool null_records;
    cugeo_geometry_cudf_status status;
  };
  Violation const violations[] = {
      {"records null with a count", {}, 1, true, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
      {"reserved0 nonzero", {definition(4326, 1)}, 1, false, CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO},
      {"SRIDs descending", {definition(32631), definition(4326)}, 2, false,
       CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
      {"SRID repeated", {definition(4326), definition(4326)}, 2, false, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
      {"SRID 999000", {definition(4326), definition(999000)}, 2, false, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
      {"definition bytes null with a size", {definition(4326, 0, nullptr, 9)}, 1, false,
       CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
  };
  for (auto const& violation : violations) {
    ContextResources resources;
    resources.crs_definitions = violation.null_records ? nullptr : violation.records.data();
    resources.crs_definition_count = violation.count;
    cugeo_geometry_cudf_context* context{};
    auto diag = diagnostic();
    auto const status = cugeo::geometry::cudf::test::try_create_native_context(resources, &context, &diag);
    ++g_checks;
    CHECK(status == violation.status && context == nullptr, "[%s] status %d, want %d (%s)",
          violation.name, status, violation.status, diag.message);
  }
  // The boundary: SRID 998999, an empty definition and a null pointer with
  // size 0 are accepted.
  cugeo_geometry_cudf_crs_definition const accepted[] = {definition(4326), definition(998999, 0, nullptr, 0)};
  ContextResources resources;
  resources.crs_definitions = accepted;
  resources.crs_definition_count = std::size(accepted);
  cugeo_geometry_cudf_context* context{};
  auto diag = diagnostic();
  auto const status = cugeo::geometry::cudf::test::try_create_native_context(resources, &context, &diag);
  ++g_checks;
  CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS && context != nullptr, "valid catalog: status %d (%s)", status,
        diag.message);
  cugeo_geometry_cudf_context_release(context);
}

void refusals() {
  {
    Context without_catalog;
    expect_refused(without_catalog, "context without an SRID catalog");
  }
#if !CUGEO_GEOMETRY_CUDF_TEST_WITH_CUGEO_PROJ
  Context context{catalog_resources()};
  expect_refused(context, "image without cugeo-proj");
#endif
}

}  // namespace

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  sections("refusals", [] { refusals(); });
  sections("catalog", [] { catalog_validation(); });
  sections("status_rows", [] { status_rows(); });
#if CUGEO_GEOMETRY_CUDF_TEST_WITH_CUGEO_PROJ
  sections("cases", [] {
    Context context{catalog_resources()};
    cases(context);
  });
  sections("cache", [] { cache_preparation(); });
  sections("producer_abi", [] {
    Context context{catalog_resources()};
    producer_abi(context);
  });
  sections("demand", [] {
    Context context{catalog_resources()};
    demand(context);
  });
  sections("wkb_storage", [] {
    Context context{catalog_resources()};
    wkb_storage(context);
  });
#else
  bool without_proj = false;
  for (auto const* name : {"cases", "cache", "producer_abi", "demand", "wkb_storage"}) {
    without_proj = sections.unavailable(name) || without_proj;
  }
#endif
  sections.finish();
  std::printf("live ST_Transform: %d checks PASS (worst horizontal error %.3g m)\n", g_checks,
              g_worst_metres);
#if !CUGEO_GEOMETRY_CUDF_TEST_WITH_CUGEO_PROJ
  if (without_proj) {
    std::printf("SKIP cases, cache, producer_abi, demand, wkb_storage: image without cugeo-proj (CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ=OFF)\n");
    return 77;
  }
#endif
  return 0;
}
