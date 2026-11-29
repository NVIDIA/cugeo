// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Merge tier by default; a row count adds fixed-seed on-demand sampling per zone.
#include <cugeo/proj/experimental/device/detail/utm_row.cuh>
#include <cuda_runtime.h>
#include "utm_wrapped_cases.hpp"
#include <geodesic.h>
#include <proj.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace d = cugeo::proj::experimental::device_v1::detail;
struct Row {
  double a, b;
  bool inverse;
  double x[2]{}, y[2]{};
  std::uint8_t cause[2]{};
};
struct Worst {
  double metres = -1;
  unsigned zone = 0, mode = 0, arithmetic = 0;
  bool south = false, beyond = false;
  Row row{};
  PJ_XY expected{};
};

static void check(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

#include "utm_primitives.cuh"
#include "utm_retained.cuh"

__global__ void evaluate(Row* rows, std::size_t count,
                         cugeo_proj_device_utm_descriptor descriptor) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  auto& r = rows[i];
  d::wgs84_zone_parameters fixed{descriptor.zone, descriptor.south != 0, descriptor.arithmetic_profile};
  d::descriptor_parameters prepared{descriptor};
  if (r.inverse) {
    r.cause[0] = d::inverse(r.a, r.b, fixed, &r.x[0], &r.y[0]);
    r.cause[1] = d::inverse(r.a, r.b, prepared, &r.x[1], &r.y[1]);
  } else {
    r.cause[0] = d::forward(r.a, r.b, fixed, &r.x[0], &r.y[0]);
    r.cause[1] = d::forward(r.a, r.b, prepared, &r.x[1], &r.y[1]);
  }
}

static std::vector<Row> corpus(unsigned zone, bool south, unsigned random_rows, bool dense) {
  std::vector<Row> rows;
  const double central = -183.0 + 6.0 * zone;
  auto neighbors = [&](double a, double b, bool inverse) {
    for (double x : {std::nextafter(a, -INFINITY), a, std::nextafter(a, INFINITY)})
      rows.push_back({x, b, inverse});
  };
  for (double delta : {-180., -90., -3., 0., 3., 90., 180.})
    for (double latitude : {-90., -80., -0.0, 0.0, 84., 90.}) {
      neighbors(central + delta, latitude, false);
      for (double toward : {-INFINITY, INFINITY})
        rows.push_back({central + delta, std::nextafter(latitude, toward), false});
    }
  for (double wrap : {-360., 0., 360.})
    for (double delta : {-3., 0., 3.})
      rows.push_back({central + delta + wrap, south ? -1. : 1., false});
  for (auto pair : std::initializer_list<std::array<double, 2>>{
           {450.46034563993021, 2.1107422826908273},
           {273.37892298126854, 2.9045487746579157},
           {451.37356997195269, -2.1982612187676178},
           {-88.021287572409534, 2.5701421322522777},
           wrapped_regression_seeds[0],
           {-264.516171162761, 2.0874124474221389},
           {-449.48722356136824, -2.05529100313841},
           {95.093388432381047, -1.6804186230655689},
           wrapped_regression_seeds[1],
           {96.142343846330633, -0.47446139154225753},
           {90.026059905391804, 0.43067490322583701},
           {94.057614254682676, 2.6626831197068261}})
    neighbors(pair[0] + central - 3., pair[1], false);
  if (zone == 57) neighbors(250.64339553087376, -2.2195951294991119, false);
  if (zone == 27) neighbors(71.322423014793358, 1.9015738409482736, false);
  if (zone == 31)
    for (double latitude : {std::nextafter(1., -INFINITY), 1., std::nextafter(1., INFINITY)})
      neighbors(43.985251119667851, latitude, false);
  // precise_sincos changes quadrant where its argument (latitude, twice the
  // latitude or the longitude offset) crosses an odd multiple of pi/4.
  for (double edge : {0., d::pi / 8, d::pi / 4, 3 * d::pi / 8}) {
    for (double sign : {-1., 1.}) {
      for (double side : {-1., 1.})
        neighbors(central + sign * (d::pi / 2 + side * edge) * (180. / d::pi),
                  south ? -1. : 1., false);
      const double latitude = sign * edge * (180. / d::pi);
      for (double value : {std::nextafter(latitude, -INFINITY), latitude,
                           std::nextafter(latitude, INFINITY)})
        rows.push_back({central + 30., value, false});
    }
  }
  // forward_coordinates rounds its sines and cosines where |lambda| > pi/3 and
  // |phi| < pi/6 + 2^-8, with lambda and phi converted as forward converts them;
  // two adjacent inputs on each side of each bound.
  auto straddle = [](double start, double sign, auto inside) {
    const double toward = sign * INFINITY;
    double x = start;
    while (inside(x)) x = std::nextafter(x, -toward);
    while (!inside(x)) x = std::nextafter(x, toward);
    const double before = std::nextafter(x, -toward);
    return std::array<double, 4>{std::nextafter(before, -toward), before, x, std::nextafter(x, toward)};
  };
  const double meridian = (zone - 0.5) * d::pi / 30.0 - d::pi;
  for (double sign : {-1., 1.}) {
    const auto longitudes = straddle(central + sign * 60., sign, [&](double longitude) {
      return std::abs(longitude * (d::pi / 180.0) - meridian) > d::pi / 3;
    });
    const auto latitudes = straddle(sign * (d::pi / 6 + 0x1p-8) * (180. / d::pi), -sign, [&](double latitude) {
      return std::abs(latitude * (d::pi / 180.0)) < d::pi / 6 + 0x1p-8;
    });
    for (double longitude : longitudes)
      for (double latitude : {.5, -20.}) rows.push_back({longitude, latitude, false});
    for (double latitude : latitudes)
      for (double side : {-1., 1.})
        for (double delta : {61., 89.}) rows.push_back({central + side * delta, latitude, false});
  }
  for (const auto point : {std::array<double, 3>{47, 9.3290072030800761, -2.5683701810787865},
                           std::array<double, 3>{58, 74.658497316404194, -2.6509726563132143},
                           std::array<double, 3>{39, 140.03575874083592, 2.4103760250096125},
                           std::array<double, 3>{58, 74.692366010588714, -2.4002961752876115},
                           std::array<double, 3>{17, -172.01658059761931, 2.5550302784046375}})
    if (zone == unsigned(point[0])) neighbors(point[1], point[2], false);
  // Rows near the equator about 90 degrees from the central meridian, where
  // sines and cosines within 1.5 ulp instead of correctly rounded ones move the
  // result past its tolerance: past 1e-6 m at |y| <= 1e8 m (the first three),
  // past 2^-47 |y| beyond.
  for (const auto point : {std::array<double, 3>{26, 59.832142331992209, 1.3858777151572175},
                           std::array<double, 3>{49, 17.545442829575897, -0.63042540520551149},
                           std::array<double, 3>{21, 36.454687168576449, -0.6418005467014869},
                           std::array<double, 3>{29, -101.73854205914076, -1.1939877499557023},
                           std::array<double, 3>{36, -53.628230427157987, 0.52104184769251849},
                           std::array<double, 3>{19, 18.004075725573468, 1.3235825503256806},
                           std::array<double, 3>{7, -227.78590174856413, -0.480168239164243},
                           std::array<double, 3>{52, 221.9151517672764, 1.2748353769948997}})
    if (zone == unsigned(point[0])) neighbors(point[1], point[2], false);
  neighbors(10 * 180 / d::pi, 1., false);
  for (double northing : {0., 3100020., -1e8, 1e8, 1e16, -1e100, 1e300,
                          -std::numeric_limits<double>::max(),
                          std::numeric_limits<double>::max()})
    for (double easting : {199980., 500000., -1e7, 1e7})
      rows.push_back({easting, northing, true});
  const double edge = 500000. + 6378137. * d::wgs84_coefficients().qn * 2.623395162778;
  neighbors(edge, 0., true);
  neighbors(1000000. - edge, 0., true);
  rows.push_back({central, std::numeric_limits<double>::denorm_min(), false});
  std::mt19937_64 rng(dense ? 90210 + 7 * zone + south : 1186 + zone);
  std::uniform_real_distribution<double> unit(-1., 1.);
  for (unsigned i = 0; i < random_rows; ++i) {
    if (dense) {
      const double side = (i & 1) ? 90. : -90.;
      const double spread = i % 3 == 0 ? .5 : (i % 3 == 1 ? 3. : 12.);
      const double latitude_spread = i % 5 == 0 ? .01 : (i % 5 < 3 ? 1. : 9.);
      rows.push_back({central + side + unit(rng) * spread + (i % 7 == 0 ? 360. : 0.),
                      unit(rng) * latitude_spread, false});
      continue;
    }
    if (i % 4 == 0)
      rows.push_back({central + 90 + unit(rng) * 10., unit(rng) * 4., false});
    else rows.push_back({unit(rng) * (10 * 180 / d::pi), unit(rng) * 90., false});
    const double northing = i % 8 == 0 ? std::copysign(std::pow(10., std::abs(unit(rng)) * 300), unit(rng))
                                     : unit(rng) * 1e8;
    rows.push_back({500000. + unit(rng) * 1.68e7, northing, true});
  }
  return rows;
}

static std::vector<Row> cutoff_corpus(PJ* oracle, unsigned zone, bool dense) {
  auto accepted = [&](double longitude, double latitude) {
    proj_errno_reset(oracle);
    const auto value = proj_trans(oracle, PJ_FWD, proj_coord(longitude, latitude, 0, 0));
    return proj_errno(oracle) == 0 && std::isfinite(value.xy.x) && std::isfinite(value.xy.y);
  };
  const std::vector<double> latitudes = dense
      ? std::vector<double>{0, 1e-9, 1e-6, 1e-3, .01, .05, .1, .2, .5, .75, 1,
                            1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, -.3, -1.1, -2.5, -4.4, -7}
      : std::vector<double>{0, .1, 2.5, -2.5, 8};
  std::vector<Row> rows;
  const double central = -183.0 + 6.0 * zone;
  for (double latitude : latitudes) for (double side : {-1., 1.})
    for (bool far : {false, true}) {
      double inside = central + side * (far ? 120. : 60.);
      double outside = central + side * 90.;
      if (accepted(outside, latitude) || !accepted(inside, latitude)) continue;
      while (std::nextafter(inside, outside) != outside) {
        double middle = .5 * (inside + outside);
        if (middle == inside || middle == outside) middle = std::nextafter(inside, outside);
        (accepted(middle, latitude) ? inside : outside) = middle;
      }
      const double toward = inside < outside ? INFINITY : -INFINITY;
      double value = inside;
      const int neighbors = dense ? 64 : 1;
      for (int i = 0; i < neighbors; ++i) value = std::nextafter(value, -toward);
      for (int i = 0; i < 2 * neighbors + 2; ++i) {
        rows.push_back({value, latitude, false});
        for (double wrap : {-360., 360.}) rows.push_back({value + wrap, latitude, false});
        value = std::nextafter(value, toward);
      }
    }
  if (rows.empty()) throw std::runtime_error("no PROJ computational cutoff comparisons");
  return rows;
}

int main(int argc, char** argv) try {
  const bool retained = argc == 2 && std::string(argv[1]) == "--retained";
  const bool primitives = argc == 2 && (std::string(argv[1]) == "--primitives" ||
                                      std::string(argv[1]) == "--primitive-diagnostics");
  unsigned random_rows = 0;
  const bool wrapped_only = argc == 2 && std::string(argv[1]) == "--wrapped";
  const bool dense = argc == 3 && std::string(argv[1]) == "--dense";
  if (!primitives && !retained && !wrapped_only && (argc == 2 || dense)) {
    std::size_t used = 0;
    const auto count = std::stoul(argv[argc - 1], &used);
    if (used != std::string(argv[argc - 1]).size() || count > 1000000)
      throw std::runtime_error("random rows per zone must be in 0..1000000");
    random_rows = unsigned(count);
  } else if (!primitives && !retained && !wrapped_only && argc != 1) throw std::runtime_error("usage: utm_numerics [--retained|--primitives|--primitive-diagnostics|--wrapped|--dense random-rows-per-zone|random-rows-per-zone]");
  const auto available = cudaSetDevice(0);
  if (available == cudaErrorNoDevice || available == cudaErrorInsufficientDriver) {
    std::puts("SKIP no usable CUDA device");
    return 77;
  }
  check(available);
  if (retained) {
    run_retained(true);
    return 0;
  }
  if (!wrapped_only) {
    run_primitives(primitives && std::string(argv[1]) == "--primitive-diagnostics");
    if (primitives) return 0;
    run_retained(false);
  }
  PJ_CONTEXT* context = proj_context_create();
  if (!context) throw std::runtime_error("PROJ context unavailable");
  proj_log_level(context, PJ_LOG_NONE);
  geod_geodesic geodesic;
  geod_init(&geodesic, 6378137., 1. / 298.257223563);
  std::size_t compared[2]{}, rejected[2]{}, divergent = 0;
  double maximum_relative = 0;
  Worst worst[2];
  for (unsigned zone = 1; zone <= 60; ++zone) for (bool south : {false, true}) {
    const unsigned epsg = (south ? 32700 : 32600) + zone;
    const std::string target = "EPSG:" + std::to_string(epsg);
    PJ* raw = proj_create_crs_to_crs(context, "EPSG:4326", target.c_str(), nullptr);
    PJ* oracle = raw ? proj_normalize_for_visualization(context, raw) : nullptr;
    proj_destroy(raw);
    if (!oracle) throw std::runtime_error("required PROJ operation unavailable");
    const char* pipeline = proj_as_proj_string(context, oracle, PJ_PROJ_5, nullptr);
    if (!pipeline) throw std::runtime_error("required PROJ pipeline unavailable");
    std::printf("PROJ %s EPSG:%u %s\n", proj_info().version, epsg, pipeline);
    cugeo_proj_plan* plan = nullptr;
    cugeo_proj_error error{sizeof(error), 0, {}};
    cugeo_proj_plan_options options{sizeof(options), 4326, epsg, 2, 1, 0, 0, 0};
    cugeo_proj_device_utm_descriptor descriptor{};
    descriptor.abi_size = sizeof(descriptor);
    descriptor.api_version = CUGEO_PROJ_DEVICE_UTM_API_VERSION;
    if (cugeo_proj_plan_create(&options, 0, 0, nullptr,  &plan, &error) != CUGEO_PROJ_SUCCESS ||
        cugeo_proj_experimental_device_utm_export(plan, &descriptor, &error) != CUGEO_PROJ_SUCCESS)
      throw std::runtime_error(error.message);
    auto run = [&](std::vector<Row> rows) {
      if (rows.empty()) throw std::runtime_error("empty numerical corpus");
      Row* device;
      check(cudaMalloc(&device, rows.size() * sizeof(Row)));
      check(cudaMemcpy(device, rows.data(), rows.size() * sizeof(Row), cudaMemcpyHostToDevice));
      evaluate<<<(rows.size() + 255) / 256, 256>>>(device, rows.size(), descriptor);
      check(cudaGetLastError());
      check(cudaMemcpy(rows.data(), device, rows.size() * sizeof(Row), cudaMemcpyDeviceToHost));
      check(cudaFree(device));
      for (const auto& row : rows) {
        proj_errno_reset(oracle);
        const auto expected = proj_trans(oracle, row.inverse ? PJ_INV : PJ_FWD,
                                         proj_coord(row.a, row.b, 0, 0));
        const bool ok = proj_errno(oracle) == 0 && std::isfinite(expected.xy.x) && std::isfinite(expected.xy.y);
        for (unsigned mode = 0; mode < 2; ++mode) {
          if (ok != (row.cause[mode] == CUGEO_PROJ_ROW_FAILURE_NONE)) {
            std::fprintf(stderr, "status EPSG:%u inverse=%d mode=%u input=%.17g,%.17g PROJ=%d GPU=%d\n",
                         epsg, row.inverse, mode, row.a, row.b, ok, row.cause[mode] == CUGEO_PROJ_ROW_FAILURE_NONE);
            throw std::runtime_error("computational acceptance mismatch");
          }
          if (!ok) {
            if (std::isfinite(row.a) && std::isfinite(row.b)) {
              const auto expected_cause = proj_errno(oracle) == PROJ_ERR_COORD_TRANSFM_INVALID_COORD ||
                  proj_errno(oracle) == PROJ_ERR_COORD_TRANSFM_OUTSIDE_PROJECTION_DOMAIN
                      ? CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN : CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
              if (row.cause[mode] != expected_cause)
                throw std::runtime_error("PROJ computational failure cause mismatch");
            }
            continue;
          }
          double metres;
          if (row.inverse)
            geod_inverse(&geodesic, expected.xy.y, expected.xy.x, row.y[mode], row.x[mode], &metres, nullptr, nullptr);
          else metres = std::hypot(row.x[mode] - expected.xy.x, row.y[mode] - expected.xy.y);
          // docs/operations.md: beyond 1e8 m of northing, host libm rounding
          // differences in PROJ's sine and cosine allow up to 2^-47 |y|.
          const double northing = std::abs(expected.xy.y);
          const bool magnified = !row.inverse && northing > 1e8;
          if (!std::isfinite(metres) || metres > (magnified ? std::max(1e-6, 0x1p-47 * northing) : 1e-6)) {
            std::fprintf(stderr, "numerics EPSG:%u inverse=%d mode=%u input=%.17g,%.17g error=%.17g m\n",
                         epsg, row.inverse, mode, row.a, row.b, metres);
            throw std::runtime_error("maximum horizontal agreement exceeded");
          }
          if (metres > 1e-6) {
            ++divergent;
            maximum_relative = std::max(maximum_relative, metres / northing);
          } else if (metres > worst[row.inverse].metres)
            worst[row.inverse] = {metres, zone, mode, descriptor.arithmetic_profile, south, magnified, row, expected.xy};
        }
        if (ok) ++compared[row.inverse]; else ++rejected[row.inverse];
      }
    };
    if (wrapped_only) run({{500000., 0., true}, {500000., 1e300, true}});
    else run(corpus(zone, south, random_rows, dense));
    std::vector<Row> wrapped;
    for (const auto& point : wrapped_forward_cases(zone)) wrapped.push_back({point[0], point[1], false});
    run(wrapped);
    run(cutoff_corpus(oracle, zone, dense));
    // Invalid inputs have a separate corpus from computational-domain failures.
    run({{NAN, 0., false}, {0., INFINITY, false}, {1e300, 1., false},
         {0., 91., false}, {INFINITY, 0., true}, {0., NAN, true}});
    cugeo_proj_plan_release(plan);
    proj_destroy(oracle);
  }
  proj_context_destroy(context);
  if (!compared[0] || !compared[1] || !rejected[0] || !rejected[1])
    throw std::runtime_error("missing success or rejection comparisons");
  std::printf("PASS seeds=1186+zone/90210+7*zone+south dense=%d random-per-zone=%u forward=%zu rejected=%zu max=%.17g m inverse=%zu rejected=%zu max=%.17g m; fixed and prepared coefficients\n",
              dense, random_rows, compared[0], rejected[0], worst[0].metres, compared[1], rejected[1], worst[1].metres);
  std::printf("reference rounding rows=%zu max=%.3g |y|\n", divergent, maximum_relative);
  for (const bool inverse : {false, true}) {
    const auto& w = worst[inverse];
    std::printf("worst %s zone=%u%c mode=%u arithmetic=%u input=%a,%a PROJ=%.17g,%.17g cuGeo=%.17g,%.17g error=%.17g m beyond-1e8=%d\n",
                inverse ? "inverse" : "forward", w.zone, w.south ? 'S' : 'N', w.mode, w.arithmetic, w.row.a, w.row.b,
                w.expected.x, w.expected.y, w.row.x[w.mode], w.row.y[w.mode], w.metres, w.beyond);
  }
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "FAIL: %s\n", error.what());
  return 1;
}
