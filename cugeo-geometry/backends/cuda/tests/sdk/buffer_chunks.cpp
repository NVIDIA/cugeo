// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_geometry_derive_device BUFFER under a device budget its column does
// not fit in: the provider buffers the column a range of rows at a time,
// and the output (every array, every bit) and the refusals (status and
// message: the row and reason) must equal a context with room for the
// whole column. Columns: generated polygons, multi-part rows and lines with
// NULL and EMPTY rows, the same with a row selection, a Point column,
// columns holding rows the floating noder refuses and the snap-rounding
// noder answers (tests/geometry/fixtures/buffer-snap-oracle.tsv), and
// columns holding a row whose buffer curves leave binary64's range, which
// is refused when selected and derives NULL when not. The tight budget
// is derived from the roomy run's own figures, so the whole column, and its
// first halves, exceed it.
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + what);
}

template <class T>
T descriptor() {
    T value{};
    value.struct_size = sizeof(value);

    return value;
}

void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        throw std::runtime_error(std::to_string(status) + ": " + diagnostic.message);
}

cugeo_geometry_cuda_geometry_identity identity(std::uint64_t value) {
    cugeo_geometry_cuda_geometry_identity result{};
    result.hi = result.assurance_hi = value;
    result.lo = result.assurance_lo = value + 1;
    result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    result.srid = 4326;
    return result;
}

template <class T>
std::vector<T> download(const void* pointer, std::size_t count) {
    std::vector<T> host(count);
    if (count)
        cuda(cudaMemcpy(host.data(), pointer, count * sizeof(T), cudaMemcpyDeviceToHost),
             "download");
    return host;
}

// --- WKB rows -----------------------------------------------------------

struct Wkb {
    std::vector<std::uint8_t> bytes;
    void u8(std::uint8_t v) { bytes.push_back(v); }
    void u32(std::uint32_t v) {
        for (int i = 0; i < 4; ++i) bytes.push_back(std::uint8_t(v >> (8 * i)));
    }
    void f64(double v) {
        std::uint64_t bits;
        std::memcpy(&bits, &v, 8);
        for (int i = 0; i < 8; ++i) bytes.push_back(std::uint8_t(bits >> (8 * i)));
    }
    void header(std::uint32_t type) { u8(1), u32(type); }
};

using Ring = std::vector<std::pair<double, double>>;

void put_ring(Wkb& w, const Ring& ring) {
    w.u32(std::uint32_t(ring.size()));
    for (const auto& p : ring) w.f64(p.first), w.f64(p.second);
}

std::vector<std::uint8_t> polygon(const std::vector<Ring>& rings) {
    Wkb w;
    w.header(3);
    w.u32(std::uint32_t(rings.size()));
    for (const auto& r : rings) put_ring(w, r);
    return w.bytes;
}

std::vector<std::uint8_t> multipolygon(const std::vector<std::vector<Ring>>& parts) {
    Wkb w;
    w.header(6);
    w.u32(std::uint32_t(parts.size()));
    for (const auto& p : parts) {
        const auto part = polygon(p);
        w.bytes.insert(w.bytes.end(), part.begin(), part.end());
    }
    return w.bytes;
}

std::vector<std::uint8_t> linestring(const Ring& points) {
    Wkb w;
    w.header(2);
    put_ring(w, points);
    return w.bytes;
}

std::vector<std::uint8_t> point(double x, double y) {
    Wkb w;
    w.header(1);
    w.f64(x), w.f64(y);
    return w.bytes;
}

struct Random {
    std::uint64_t state;
    double next() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return double(state >> 11) * 0x1p-53;
    }
};

// A star of n vertices (radii in [0.5, 1]) around (x, y), clockwise when
// `hole`.
Ring star(int n, double x, double y, double scale, Random& random, bool hole = false) {
    Ring ring;
    for (int i = 0; i < n; ++i) {
        const int k = hole ? n - i : i;
        const double t = 2.0 * M_PI * k / n, r = scale * (0.5 + 0.5 * random.next());
        ring.emplace_back(x + r * std::cos(t), y + r * std::sin(t));
    }
    ring.push_back(ring.front());
    return ring;
}

Ring zigzag(int n, double x, double y, Random& random) {
    Ring line;
    for (int i = 0; i < n; ++i)
        line.emplace_back(x + 0.01 * i, y + (i % 2 ? 0.02 : -0.02) * random.next());
    return line;
}

// A column: rows of WKB, nullopt-like rows marked in `null`.
struct Column {
    std::vector<std::vector<std::uint8_t>> rows;
    std::vector<bool> null;
    void add(std::vector<std::uint8_t> row) { rows.push_back(std::move(row)), null.push_back(false); }
    void add_null() { rows.emplace_back(), null.push_back(true); }
};

Column regions(int count, std::uint64_t seed) {
    Random random{seed};
    Column column;
    for (int i = 0; i < count; ++i) {
        const double x = 3.0 * (i % 40), y = 3.0 * (i / 40);
        switch (i % 7) {
            case 0:
                column.add(polygon({star(40 + int(400 * random.next()), x, y, 1.0, random),
                                    star(12, x, y, 0.2, random, true)}));
                break;
            case 1:
                column.add(multipolygon({{star(30, x, y, 0.6, random)},
                                         {star(200, x + 1.2, y, 0.5, random)}}));
                break;
            case 2:
                column.add(linestring(zigzag(50 + int(200 * random.next()), x, y, random)));
                break;
            case 3:
                if (i % 3) column.add_null();
                else column.add(polygon({}));  // POLYGON EMPTY
                break;
            default:
                column.add(polygon({star(8 + int(150 * random.next()), x, y, 1.0, random)}));
        }
    }
    return column;
}

Column points(int count, std::uint64_t seed) {
    Random random{seed};
    Column column;
    for (int i = 0; i < count; ++i) {
        if (i % 97 == 13) column.add_null();
        else column.add(point(100 * random.next(), 100 * random.next()));
    }
    return column;
}

std::vector<std::uint8_t> from_hex(const std::string& hex) {
    std::vector<std::uint8_t> out;
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2)
        out.push_back(std::uint8_t(std::stoi(hex.substr(i, 2), nullptr, 16)));
    return out;
}

struct Snapped {
    std::vector<std::uint8_t> wkb;
    double distance;
};

// Every fixture row the floating noder refuses at its distance, by name.
std::map<std::string, Snapped> snapped_rows() {
    std::ifstream file(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                       "/tests/geometry/fixtures/buffer-snap-oracle.tsv");
    expect(file.good(), "open buffer-snap-oracle.tsv");
    std::string line;
    std::getline(file, line);
    std::map<std::string, Snapped> out;
    while (std::getline(file, line)) {
        std::vector<std::string> fields;
        std::stringstream stream(line);
        for (std::string field; std::getline(stream, field, '\t');) fields.push_back(field);
        if (fields.size() >= 4 && fields[1] == "refused")
            out[fields[0]] = {from_hex(fields[3]), std::stod(fields[2])};
    }
    expect(!out.empty(), "refused fixture rows");
    return out;
}

// --- contexts --------------------------------------------------------------

struct Output {
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    std::string message;
    cugeo_geometry_cuda_stats stats = descriptor<cugeo_geometry_cuda_stats>();
    std::vector<double> coordinates;
    std::vector<std::uint8_t> states, families, dimensions;
    std::vector<std::uint64_t> row_parts, part_rings, ring_coordinates;
    std::uint64_t owned_peak = 0;
    std::uint64_t owned_input = 0;  // owned device bytes with the input decoded
};

class Context {
  public:
    explicit Context(std::uint64_t owned_bytes) {
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = owned_bytes;
        options.owned_device_limit_state = &owned_peak_;
        options.owned_device_limit = [](void* state, std::uint64_t owned) {
            auto& peak = *static_cast<std::uint64_t*>(state);
            if (owned > peak) peak = owned;
            return UINT64_MAX;
        };

        options.host_output_bytes = UINT64_C(64) * 1024 * 1024;
        options.output_rows = UINT64_C(1) << 20;
        options.point_tile = 128;
        options.work_per_launch = 128;
        check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context_, &diagnostic_), diagnostic_);
        check(cugeo_geometry_cuda_context_cuda_identity(context_, &native_, &ordinal_, &diagnostic_),
              diagnostic_);
        cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream");
    }
    ~Context() {
        cudaStreamDestroy(stream_);
        cugeo_geometry_cuda_context_release(context_);
    }
    Context(const Context&) = delete;

    // The buffer of `column` (selection applied) at `distance`.
    Output buffer(const Column& column, double distance,
                  const std::vector<std::uint8_t>* selected = nullptr) {
        Output out;
        cugeo_geometry_cuda_geometry* input = decode(column, out.owned_input);
        auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
        void* device_selected = nullptr;
        if (selected != nullptr) {
            cuda(cudaMalloc(&device_selected, selected->size()), "malloc");
            // On the producer stream: a pageable cudaMemcpy may return before
            // its copy lands, and the SDK orders its reads after
            // producer_stream only (a non-blocking stream, which does not
            // wait for the legacy default stream).
            cuda(cudaMemcpyAsync(device_selected, selected->data(), selected->size(),
                                 cudaMemcpyHostToDevice, stream_),
                 "upload selection");
            request.selected = static_cast<const std::uint8_t*>(device_selected);
            request.selected_bytes = selected->size();
        }
        request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER;
        request.distance = distance;
        request.quadrant_segments = 8;
        request.identity = identity(200);
        request.cuda_context = native_;
        request.device_ordinal = ordinal_;
        request.producer_stream = reinterpret_cast<CUstream>(stream_);
        cugeo_geometry_cuda_geometry* derived = nullptr;
        out.status = cugeo_geometry_cuda_geometry_derive_device(context_, input, &request, &derived,
                                                  &out.stats, &diagnostic_);
        out.message = diagnostic_.message;
        cudaFree(device_selected);
        cugeo_geometry_cuda_geometry_release(input);
        if (out.status == CUGEO_GEOMETRY_CUDA_SUCCESS) {
            storage(derived, out);
            cugeo_geometry_cuda_geometry_release(derived);
        }
        out.owned_peak = owned_peak_;
        return out;
    }

  private:
    cugeo_geometry_cuda_geometry* decode(const Column& column, std::uint64_t& owned) {
        std::vector<std::uint8_t> payload, validity((column.rows.size() + 7) / 8, 0);
        std::vector<std::int32_t> offsets{0};
        for (std::size_t i = 0; i < column.rows.size(); ++i) {
            payload.insert(payload.end(), column.rows[i].begin(), column.rows[i].end());
            offsets.push_back(std::int32_t(payload.size()));
            if (!column.null[i]) validity[i / 8] |= std::uint8_t(1u << (i % 8));
        }
        auto in = descriptor<cugeo_geometry_cuda_wkb_host_column_desc>();
        in.kind = CUGEO_GEOMETRY_CUDA_ANY;
        in.rows = column.rows.size();
        in.payload = payload.data();
        in.payload_bytes = payload.size();
        in.offsets = offsets.data();
        in.offsets_bytes = offsets.size() * 4;
        in.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
        in.validity = validity.data();
        in.validity_bytes = validity.size();
        in.identity = identity(100);
        cugeo_geometry_cuda_geometry* geometry = nullptr;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        check(cugeo_geometry_cuda_geometry_decode_wkb_host(context_, &in, &geometry, &stats, &diagnostic_),
              diagnostic_);
        owned = stats.context_owned_device_bytes;
        return geometry;
    }

    void storage(cugeo_geometry_cuda_geometry* geometry, Output& out) {
        auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
        cugeo_geometry_cuda_device_lease* lease{};
        check(cugeo_geometry_cuda_geometry_borrow_storage_device(geometry, reinterpret_cast<CUstream>(stream_),
                                                   &view, &lease, &diagnostic_),
              diagnostic_);
        cuda(cudaStreamSynchronize(stream_), "sync");
        const auto& g = view.geometry;
        out.coordinates = download<double>(g.coordinates, g.coordinates_bytes / 8);
        out.states = download<std::uint8_t>(g.states, g.states_bytes);
        out.dimensions = download<std::uint8_t>(g.dimensions, g.dimensions_bytes);
        out.families = download<std::uint8_t>(g.families, g.families_bytes);
        out.row_parts = download<std::uint64_t>(g.row_parts, g.row_parts_bytes / 8);
        out.part_rings = download<std::uint64_t>(g.part_rings, g.part_rings_bytes / 8);
        out.ring_coordinates =
            download<std::uint64_t>(g.ring_coordinates, g.ring_coordinates_bytes / 8);
        check(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic_), diagnostic_);
    }

    std::uint64_t owned_peak_ = 0;
    cugeo_geometry_cuda_diagnostic diagnostic_ = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_context* context_{};
    CUcontext native_{};
    int32_t ordinal_{};
    cudaStream_t stream_{};
};

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// A budget the whole column's buffer exceeds: the input, the output twice
// (the chunks' outputs and the appended column) and a third of the roomy
// run's scratch.
std::uint64_t tight_budget(const Output& roomy) {
    return roomy.owned_input + 2 * roomy.stats.retained_bytes + roomy.stats.scratch_bytes / 3;
}

struct Footprint {
    std::uint64_t scratch, owned;
};

int compared = 0;

void agree(const std::string& name, const Column& column, double distance,
           const std::vector<std::uint8_t>* selected = nullptr,
           const Footprint* ceiling = nullptr) {
    Output roomy;
    {
        Context context(UINT64_C(8) << 30);
        roomy = context.buffer(column, distance, selected);
    }
    check(roomy.status, descriptor<cugeo_geometry_cuda_diagnostic>());
    std::printf("%s: roomy owned peak %llu, scratch %llu bytes\n", name.c_str(),
                static_cast<unsigned long long>(roomy.owned_peak),
                static_cast<unsigned long long>(roomy.stats.scratch_bytes));
    if (ceiling) {
        expect(roomy.stats.scratch_bytes <= ceiling->scratch,
               name + ": scratch reuse exceeds the no-reuse scratch peak");
        expect(roomy.owned_peak <= ceiling->owned,
               name + ": scratch reuse exceeds the no-reuse owned peak");
    }
    const std::uint64_t budget = tight_budget(roomy);
    expect(roomy.owned_input + roomy.stats.retained_bytes + roomy.stats.scratch_bytes > budget,
           name + ": the tight budget admits the whole column");
    Context context(budget);
    const Output tight = context.buffer(column, distance, selected);
    expect(tight.status == CUGEO_GEOMETRY_CUDA_SUCCESS, name + ": chunked buffer failed: " + tight.message);
    expect(tight.stats.scratch_bytes < roomy.stats.scratch_bytes,
           name + ": the tight run did not run in chunks");
    expect(same_bits(tight.coordinates, roomy.coordinates) && same_bits(tight.states, roomy.states) &&
               same_bits(tight.families, roomy.families) &&
               same_bits(tight.dimensions, roomy.dimensions) &&
               same_bits(tight.row_parts, roomy.row_parts) &&
               same_bits(tight.part_rings, roomy.part_rings) &&
               same_bits(tight.ring_coordinates, roomy.ring_coordinates),
           name + ": chunked output differs");
    ++compared;
    std::printf("%s: %zu rows, %zu vertices, scratch %llu -> %llu bytes under a %llu-byte budget\n",
                name.c_str(), roomy.states.size(), roomy.coordinates.size() / 4,
                static_cast<unsigned long long>(roomy.stats.scratch_bytes),
                static_cast<unsigned long long>(tight.stats.scratch_bytes),
                static_cast<unsigned long long>(budget));
}

// Rows the union refuses among ordinary rows, the least of them `row`: the
// whole column is refused CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming `row`, and the chunked
// run reports the same status and message (row and reason).
void refusals_agree(const std::string& name, const Column& column, double distance,
                    const Column& budget_column, std::size_t row) {
    Output reference, roomy;
    {
        Context context(UINT64_C(8) << 30);
        reference = context.buffer(budget_column, distance);
        roomy = context.buffer(column, distance);
    }
    check(reference.status, descriptor<cugeo_geometry_cuda_diagnostic>());
    expect(roomy.status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
           name + ": the whole column does not refuse: " + roomy.message);
    expect(roomy.message.find("buffer of row " + std::to_string(row) + ": ") == 0,
           name + ": the failure does not name row " + std::to_string(row) + ": " +
               roomy.message);
    Context context(tight_budget(reference));
    const Output tight = context.buffer(column, distance);
    expect(tight.status == roomy.status && tight.message == roomy.message,
           name + ": chunked refusal '" + tight.message + "' differs from '" + roomy.message +
               "'");
    ++compared;
    std::printf("%s: %s\n", name.c_str(), roomy.message.c_str());
}

}  // namespace

int main() {
    try {
        const Column column = regions(1400, 7);
        agree("regions", column, 0.05);
        std::vector<std::uint8_t> selected(column.rows.size());
        for (std::size_t i = 0; i < selected.size(); ++i) selected[i] = (i * 7919) % 5 != 0;
        agree("selected regions", column, 0.05, &selected);
        agree("points", points(60000, 11), 0.5);

        // A row the floating noder refuses in the second half of the
        // column, then twice: snap-rounded the same in chunks.
        // Physical footprint ceilings from the same column with workspace
        // reuse disabled (contracts/allocation-accounting.md). Reuse must fit
        // both its scratch footprint and its context-owned footprint.
        const Footprint snap_ceiling{UINT64_C(1052770304), UINT64_C(1059061760)};
        for (const auto& [row_name, row] : snapped_rows()) {
            Column with = column;
            with.rows[1000] = row.wkb, with.null[1000] = false;
            const auto* ceiling = row_name == "grid-1e6-refused" ? &snap_ceiling : nullptr;
            agree("snapped " + row_name, with, row.distance, nullptr, ceiling);
            with.rows[1300] = row.wkb, with.null[1300] = false;
            agree("snapped " + row_name + " twice", with, row.distance, nullptr, ceiling);
        }
        // Curves can leave binary64 range even though SQL spatial extension 3.6.4
        // answers POLYGON EMPTY (contracts/geometry-functions.md).
        {
            Column with = column;
            const double s = 1e308;
            with.rows[1000] = polygon({{{-s, -s}, {s, -s}, {s, 0}, {-s, s}, {-s, -s}}});
            with.null[1000] = false;
            refusals_agree("refused out of range", with, 1e150, column, 1000);
            with.rows[1300] = with.rows[1000], with.null[1300] = false;
            refusals_agree("refused out of range twice", with, 1e150, column, 1000);
            // Unselected, those rows derive NULL and the call succeeds.
            std::vector<std::uint8_t> demanded(with.rows.size(), 1);
            demanded[1000] = demanded[1300] = 0;
            Context context(UINT64_C(8) << 30);
            const Output suppressed = context.buffer(with, 1e150, &demanded);
            expect(suppressed.status == CUGEO_GEOMETRY_CUDA_SUCCESS,
                   "unselected out-of-range rows: " + suppressed.message);
            expect(suppressed.states[1000] == CUGEO_GEOMETRY_CUDA_NULL && suppressed.states[1300] == CUGEO_GEOMETRY_CUDA_NULL,
                   "unselected out-of-range rows derive NULL");
        }
        std::printf("buffer chunks: %d columns identical to a whole-column run\n", compared);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
