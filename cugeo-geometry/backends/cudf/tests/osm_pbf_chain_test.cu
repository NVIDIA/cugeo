// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// OSM PBF multipolygon ring chaining against a brute-force model that scans
// every member for each endpoint, and its O(m log m) endpoint-matching work
// bound (contracts/osm-pbf-source.md, "Geometry and identity").
#include "osm_pbf_chain.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace cugeo::geometry::cudf::detail::osm_pbf;

void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
template <class T>
struct Device {
  T* data{};
  std::size_t size{};
  explicit Device(std::vector<T> const& host) : size(host.size()) {
    check(cudaMalloc(&data, (size ? size : 1) * sizeof(T)));
    if (size) check(cudaMemcpy(data, host.data(), size * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~Device() { cudaFree(data); }
  Device(Device const&) = delete;
  Device& operator=(Device const&) = delete;
  std::vector<T> read() const {
    std::vector<T> host(size);
    if (size) check(cudaMemcpy(host.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }
};

struct Input {
  std::vector<Entity> ways, relations;
  std::vector<Coord> coords;
  std::vector<Member> members;
  std::vector<std::string> names;
  i64 way(std::vector<Coord> const& points, bool area = false) {
    Entity w{};
    w.coord_first = coords.size();
    w.coord_count = points.size();
    w.area = w.polygon_significant = area;
    coords.insert(coords.end(), points.begin(), points.end());
    ways.push_back(w);
    return static_cast<i64>(ways.size() - 1);
  }
  void relation(std::string name, std::vector<Member> const& list, i64 inherited = -1,
                Layer layer = Layer::multipolygons) {
    Entity r{};
    r.layer = layer;
    r.refs = members.size();
    r.ref_count = list.size();
    r.inherited = inherited;
    members.insert(members.end(), list.begin(), list.end());
    relations.push_back(r);
    names.push_back(std::move(name));
  }
};
Member member(i64 way, unsigned role = 1, unsigned type = 1) {
  Member m{};
  m.way = type == 1 ? way : -1;
  m.type = type;
  m.role = role;
  return m;
}

struct Result {
  std::vector<Member> members;
  std::vector<Entity> relations;
  std::vector<u64> sizes;
};
bool same_point(Coord a, Coord b) { return a.x == b.x && a.y == b.y; }
Result model(Input const& in) {
  Result out{in.members, in.relations, std::vector<u64>(in.members.size())};
  auto& ms = out.members;
  auto eligible = [&](Member const& m) {
    return m.type == 1 && m.role != 3 && m.way >= 0 && in.ways[m.way].coord_count >= 2;
  };
  auto at = [&](Member const& m, bool last) {
    auto const& w = in.ways[m.way];
    return in.coords[w.coord_first + (last ? w.coord_count - 1 : 0)];
  };
  for (auto& rel : out.relations) {
    if (rel.layer != Layer::multipolygons) continue;
    auto begin = rel.refs, end = rel.refs + rel.ref_count;
    bool good = true, any = false;
    for (auto j = begin; j < end; ++j) {
      auto const& m = ms[j];
      if (m.type != 1 || m.role == 3) continue;
      if (!eligible(m)) { good = false; continue; }
      auto const& w = in.ways[m.way];
      if (rel.inherited == -1 && m.role == 1 && w.area && w.polygon_significant) rel.inherited = m.way;
    }
    for (auto seed = begin; seed < end; ++seed) {
      if (!eligible(ms[seed]) || ms[seed].ring >= 0) continue;
      any = true;
      ms[seed].ring = static_cast<i64>(seed);
      auto start = at(ms[seed], false);
      u64 current = seed, total = 1;
      bool closed = false;
      for (;;) {
        auto& m = ms[current];
        total += in.ways[m.way].coord_count - 1;
        auto endpoint = at(m, !m.reverse);
        if (same_point(start, endpoint)) { closed = true; break; }
        i64 next = -1;
        for (auto j = begin; j < end && next < 0; ++j) {
          auto& c = ms[j];
          if (!eligible(c) || c.ring >= 0) continue;
          if (same_point(endpoint, at(c, false)) || same_point(endpoint, at(c, true))) {
            c.reverse = !same_point(endpoint, at(c, false));
            next = static_cast<i64>(j);
          }
        }
        if (next < 0) break;
        m.next = next;
        ms[next].ring = static_cast<i64>(seed);
        current = static_cast<u64>(next);
      }
      if (!closed) good = false;
      else out.sizes[seed] = total;
    }
    rel.significant = good && any;
    if (!rel.significant) for (auto j = begin; j < end; ++j) out.sizes[j] = 0;
  }
  return out;
}

__global__ void chain(View d, u64 const* offsets, Endpoint const* keys, u64 const* entries, u64* head, u64* sizes,
                      u64* work) {
  for (u64 r = blockIdx.x * blockDim.x + threadIdx.x; r < d.nr; r += u64(gridDim.x) * blockDim.x) {
    auto at = offsets[r];
    if (d.relations[r].layer == Layer::multipolygons)
      work[r] = chain_relation(d, d.relations[r], keys + at, entries + at, head + at, sizes);
  }
}

// Ways k = 0..m-1 run from p(k) to p(k+1 mod m); after the seed the members
// are listed against the chain direction.
void reversed(Input& in, u64 m) {
  auto p = [](u64 k) { return Coord{double(k), 0.5 * double(k % 7)}; };
  std::vector<i64> ways;
  for (u64 k = 0; k < m; ++k) ways.push_back(in.way({p(k), p(k + 1 == m ? 0 : k + 1)}));
  std::vector<Member> list{member(ways[0])};
  for (u64 k = m; k-- > 1;) list.push_back(member(ways[k]));
  in.relation("reversed chain of " + std::to_string(m), list);
}
// Ways a(k) -> q, then q -> a(k): every lookup of q is ambiguous and must pass
// members consumed earlier.
void figure_eight(Input& in, u64 k) {
  Coord q{-1, -1};
  std::vector<Member> list;
  for (u64 i = 0; i < k; ++i) list.push_back(member(in.way({{double(i), 3}, q})));
  for (u64 i = 0; i < k; ++i) list.push_back(member(in.way({q, {double(i), 3}})));
  in.relation("figure eight of " + std::to_string(2 * k), list);
}
// Ways a(k) -> q: every ring is open, and each seed's lookup of q passes the
// seeds and members consumed before it.
void fan(Input& in, u64 m) {
  std::vector<Member> list;
  for (u64 i = 0; i < m; ++i) list.push_back(member(in.way({{double(i), 5}, {-2, -2}})));
  in.relation("open fan of " + std::to_string(m), list);
}
void random_relations(Input& in, std::uint32_t seed, unsigned count) {
  std::mt19937 rng(seed);
  auto pick = [&](unsigned n) { return unsigned(rng() % n); };
  // Zero coordinates are sometimes negative zero, equal to positive zero, and
  // some ordinates are one ulp above an integer, apart from it in the lowest bit.
  auto ordinate = [&] {
    auto v = double(pick(3));
    if (pick(5) == 0) return std::nextafter(v, 3.0);
    return v == 0 && pick(2) ? -v : v;
  };
  auto point = [&] { return Coord{ordinate(), ordinate()}; };
  std::vector<i64> pool;
  for (unsigned i = 0; i < 48; ++i) {
    std::vector<Coord> points;
    auto n = i < 4 ? i % 2 : 2 + pick(3);
    for (unsigned k = 0; k < n; ++k) points.push_back(point());
    if (n >= 3 && pick(3) == 0) points.back() = points.front();
    pool.push_back(in.way(points, pick(2) == 0));
  }
  for (unsigned r = 0; r < count; ++r) {
    std::vector<Member> list;
    for (unsigned n = pick(13); n-- > 0;) {
      auto type = pick(10) == 0 ? pick(3) : 1u;
      list.push_back(member(pick(12) == 0 ? -1 : pool[pick(pool.size())], pick(4), type));
    }
    // Relations of other layers hold no endpoints and are left unchained.
    auto layer = pick(4) == 0 ? Layer::multilinestrings : Layer::multipolygons;
    in.relation("random " + std::to_string(seed) + "/" + std::to_string(r), list, pick(2) ? -1 : -2, layer);
  }
}

void run(Input const& in) {
  auto expected = model(in);
  std::vector<Ring> rings(in.members.size());
  Device<Entity> ways(in.ways), relations(in.relations);
  Device<Coord> coords(in.coords);
  Device<Member> members(in.members);
  Device<Ring> ring_records(rings);
  View d{nullptr, 0, ways.data, ways.size, relations.data, relations.size, nullptr, nullptr,
         members.data, coords.data, ring_records.data, nullptr};
  auto blocks = unsigned((in.relations.size() + 127) / 128);
  Device<u64> counts{std::vector<u64>(in.relations.size())};
  std::size_t count_bytes{};
  check(endpoint_counts(nullptr, count_bytes, d, counts.data, nullptr));
  Device<unsigned char> count_temp{std::vector<unsigned char>(count_bytes)};
  check(endpoint_counts(count_temp.data, count_bytes, d, counts.data, nullptr));
  std::vector<u64> starts;
  u64 n{};
  for (auto c : counts.read()) { starts.push_back(n); n += c; }
  u64 want{};
  for (auto const& rel : in.relations)
    for (auto j = rel.refs; j < rel.refs + rel.ref_count && rel.layer == Layer::multipolygons; ++j)
      want += in.members[j].type == 1 && in.members[j].role != 3 ? 2 : 0;
  if (n != want) throw std::runtime_error("endpoint count " + std::to_string(n) + ", want " + std::to_string(want));
  Device<u64> offsets(starts);
  Device<Endpoint> keys{std::vector<Endpoint>(n)}, sorted{std::vector<Endpoint>(n)};
  Device<u64> entries{std::vector<u64>(n)}, sorted_entries{std::vector<u64>(n)}, head{std::vector<u64>(n)};
  Device<u64> sizes(std::vector<u64>(in.members.size())), work(std::vector<u64>(in.relations.size()));
  endpoints<<<blocks, 128>>>(d, offsets.data, keys.data, entries.data);
  check(cudaGetLastError());
  std::size_t bytes{};
  check(sort_endpoints(nullptr, bytes, keys.data, sorted.data, entries.data, sorted_entries.data, n, nullptr));
  Device<unsigned char> temp{std::vector<unsigned char>(bytes)};
  check(sort_endpoints(temp.data, bytes, keys.data, sorted.data, entries.data, sorted_entries.data, n, nullptr));
  chain<<<blocks, 128>>>(d, offsets.data, sorted.data, sorted_entries.data, head.data, sizes.data, work.data);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  auto ms = members.read();
  auto rs = relations.read();
  auto ss = sizes.read();
  auto ws = work.read();
  auto rr = ring_records.read();
  for (std::size_t r = 0; r < rs.size(); ++r) {
    auto const& want = expected.relations[r];
    auto fail = [&](std::string const& what) {
      throw std::runtime_error(in.names[r] + ": " + what);
    };
    if (rs[r].significant != want.significant) fail("relation completeness");
    if (rs[r].inherited != want.inherited) fail("inherited attribute way");
    for (auto j = want.refs; j < want.refs + want.ref_count; ++j) {
      auto const& got = ms[j];
      auto const& m = expected.members[j];
      auto at = " at member " + std::to_string(j - want.refs);
      if (got.ring != m.ring) fail("ring seed" + at);
      if (got.next != m.next) fail("next member" + at);
      if (got.reverse != m.reverse) fail("orientation" + at);
      if (ss[j] != expected.sizes[j] || rr[j].count != expected.sizes[j]) fail("ring coordinate count" + at);
    }
    // The documented bound: m log2(2m) + 3m for m members.
    double m = double(want.ref_count);
    if (m > 0 && double(ws[r]) > m * std::log2(2 * m) + 3 * m)
      fail("endpoint-matching work " + std::to_string(ws[r]) + " exceeds the O(m log m) bound");
  }
}
}

int main() {
  try {
    Input in;
    for (u64 m : {1, 2, 3, 64, 16384}) reversed(in, m);
    for (u64 k : {1, 2, 32, 8192}) figure_eight(in, k);
    for (u64 m : {1, 2, 64, 16384}) fan(in, m);
    in.relation("empty", {});
    random_relations(in, 3989, 4000);
    run(in);
    std::cout << "PASS " << in.relations.size() << " relations, " << in.members.size()
              << " members: ring membership, order, orientation and work bound\n";
    return 0;
  } catch (std::exception const& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
