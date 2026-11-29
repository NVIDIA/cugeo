// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/proj/proj.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <type_traits>
#include <utility>

namespace {

cugeo::proj::host_transform_io make_io(
    std::span<const double> x, std::span<const double> y,
    std::span<double> out_x, std::span<double> out_y,
    std::span<cugeo::proj::row_status> status,
    cugeo::proj::input_validity input = {},
    cugeo::proj::output_validity output = {}) {
  return {cugeo::proj::host_input_buffer(x), cugeo::proj::host_input_buffer(y),
          cugeo::proj::host_output_buffer(out_x), cugeo::proj::host_output_buffer(out_y),
          input, output, cugeo::proj::status_buffer(status), {}};
}

}  // namespace

int main() {
  static_assert(std::is_copy_constructible_v<cugeo::proj::plan>);
  static_assert(std::is_copy_constructible_v<cugeo::proj::prepared_transform>);
  static_assert(!std::is_copy_constructible_v<cugeo::proj::workspace>);
  static_assert(!std::is_copy_constructible_v<cugeo::proj::execution>);
  static_assert(!std::is_copy_constructible_v<cugeo::proj::borrowed_execution>);

  for (const auto code : std::array{
           CUGEO_PROJ_INVALID_ARGUMENT, CUGEO_PROJ_UNSUPPORTED, CUGEO_PROJ_PROJ_ERROR,
           CUGEO_PROJ_BUFFER_ERROR, CUGEO_PROJ_WORKSPACE_BUSY,
           CUGEO_PROJ_CUDA_UNAVAILABLE, CUGEO_PROJ_CUDA_ERROR,
           CUGEO_PROJ_CAPTURE_ERROR, CUGEO_PROJ_INVALID_CRS,
           CUGEO_PROJ_MISSING_RESOURCE, CUGEO_PROJ_PROJ_VERSION_REQUIRED,
           CUGEO_PROJ_OUT_OF_MEMORY, CUGEO_PROJ_INTERNAL_ERROR}) {
    auto native = cugeo::proj::detail::native_error();
    const std::string message = "mapped native error";
    std::copy(message.begin(), message.end(), native.message);
    try {
      cugeo::proj::detail::throw_error(code, native);
      assert(false);
    } catch (const cugeo::proj::error& value) {
      assert(static_cast<std::uint32_t>(value.code()) ==
             static_cast<std::uint32_t>(code));
      assert(std::string(value.what()) == message);
    }
  }

  bool rejected_view = false;
  try {
    double one = 0.0;
    static_cast<void>(
        cugeo::proj::host_input_buffer(&one, sizeof(one), 0, sizeof(one), 2));
  } catch (const cugeo::proj::error& value) {
    rejected_view = value.code() == cugeo::proj::error_code::invalid_argument;
  }
  assert(rejected_view);

  const auto thrown_code = [](auto&& call) {
    try {
      call();
    } catch (const cugeo::proj::error& value) {
      return value.code();
    }
    return cugeo::proj::error_code::success;
  };
  assert(thrown_code([] {
           static_cast<void>(cugeo::proj::plan::from_crs("EPSG:999999", "EPSG:32631"));
         }) == cugeo::proj::error_code::invalid_crs);
  assert(thrown_code([] { static_cast<void>(cugeo::proj::plan::from_epsg(4326, 4978)); }) ==
         cugeo::proj::error_code::unsupported);
  assert(thrown_code([] {
           static_cast<void>(cugeo::proj::plan::from_crs("EPSG:4326+5773", "EPSG:4979"));
         }) == cugeo::proj::error_code::missing_resource);

  auto transform = cugeo::proj::plan::from_epsg(4326, 32631);
  auto copy = transform;
  assert(copy.native_handle() == transform.native_handle());
  assert(transform.explain().find("wgs84-utm") != std::string::npos);
  assert(!cugeo::proj::capabilities().empty());
  assert(!cugeo::proj::version().empty());

  const std::array<double, 3> longitude{3.0, 3.0, 3.0};
  const std::array<double, 3> latitude{0.0, 1.0, 2.0};
  std::array<double, 3> easting{};
  std::array<double, 3> northing{};
  std::array<cugeo::proj::row_status, 3> status{};
  transform.transform(make_io(longitude, latitude, easting, northing, status));
  assert(std::abs(easting[0] - 500000.0) < 1.0e-6);
  assert(std::abs(northing[0]) < 1.0e-6);
  for (const auto value : status) {
    assert(value == cugeo::proj::row_status::ok);
  }

  std::array<double, 3> in_place_x = longitude;
  std::array<double, 3> in_place_y = latitude;
  status.fill(cugeo::proj::row_status::numerical_failure);
  transform.transform(make_io(in_place_x, in_place_y, in_place_x, in_place_y, status));
  assert(std::abs(in_place_x[0] - 500000.0) < 1.0e-6);
  assert(std::abs(in_place_y[0]) < 1.0e-6);

  struct point final {
    double x;
    double y;
  };
  std::array<point, 3> interleaved_input{{{3.0, 0.0}, {3.0, 1.0}, {3.0, 2.0}}};
  std::array<point, 3> interleaved_output{};
  transform.transform({
      cugeo::proj::host_input_buffer(
                                 reinterpret_cast<const double*>(interleaved_input.data()),
                                 sizeof(interleaved_input), 0, sizeof(point), 3),
      cugeo::proj::host_input_buffer(
                                 reinterpret_cast<const double*>(interleaved_input.data()),
                                 sizeof(interleaved_input), sizeof(double),
                                 sizeof(point), 3),
      cugeo::proj::host_output_buffer(
                                  reinterpret_cast<double*>(interleaved_output.data()),
                                  sizeof(interleaved_output), 0, sizeof(point), 3),
      cugeo::proj::host_output_buffer(
                                  reinterpret_cast<double*>(interleaved_output.data()),
                                  sizeof(interleaved_output), sizeof(double),
                                  sizeof(point), 3),
      {}, {}, cugeo::proj::status_buffer(status), {}});
  assert(std::abs(interleaved_output[0].x - 500000.0) < 1.0e-6);
  assert(std::abs(interleaved_output[1].y - 110530.15880237566) < 1.0e-6);

  std::array<double, 5> sliced_x{0.0, 3.0, 3.0, 3.0, 0.0};
  std::array<double, 5> sliced_y{0.0, 0.0, 1.0, 2.0, 0.0};
  std::array<double, 5> sliced_out_x{};
  std::array<double, 5> sliced_out_y{};
  transform.transform({
      cugeo::proj::host_input_buffer(sliced_x.data(), sizeof(sliced_x), sizeof(double),
                                 sizeof(double), 3),
      cugeo::proj::host_input_buffer(sliced_y.data(), sizeof(sliced_y), sizeof(double),
                                 sizeof(double), 3),
      cugeo::proj::host_output_buffer(sliced_out_x.data(), sizeof(sliced_out_x),
                                  sizeof(double), sizeof(double), 3),
      cugeo::proj::host_output_buffer(sliced_out_y.data(), sizeof(sliced_out_y),
                                  sizeof(double), sizeof(double), 3),
      {}, {}, cugeo::proj::status_buffer(status), {}});
  assert(std::abs(sliced_out_x[1] - 500000.0) < 1.0e-6);

  {
    const std::array<double, 4> x{3.0, std::nan(""), 3.0, 3.0};
    const std::array<double, 4> y{50.0, 50.0, 91.0, 50.0};
    std::array<double, 4> out_x{};
    std::array<double, 4> out_y{};
    std::array<cugeo::proj::row_status, 4> row_status{};
    std::array<cugeo::proj::row_failure, 4> causes{};
    causes.fill(cugeo::proj::row_failure::grid_nodata);
    std::array<std::uint8_t, 1> valid{0b00000111};
    std::array<std::uint8_t, 1> out_valid{};
    transform.transform({cugeo::proj::host_input_buffer(x), cugeo::proj::host_input_buffer(y),
                         cugeo::proj::host_output_buffer(out_x),
                         cugeo::proj::host_output_buffer(out_y),
                         cugeo::proj::input_validity(valid.data(), valid.size(), 0, x.size()),
                         cugeo::proj::output_validity(out_valid.data(), out_valid.size(), 0,
                                                      x.size()),
                         cugeo::proj::status_buffer(row_status),
                         cugeo::proj::failure_buffer(causes)});
    assert((row_status == std::array{cugeo::proj::row_status::ok,
                                     cugeo::proj::row_status::invalid_input,
                                     cugeo::proj::row_status::out_of_domain,
                                     cugeo::proj::row_status::null_input}));
    assert((causes == std::array{cugeo::proj::row_failure::none,
                                 cugeo::proj::row_failure::invalid_input,
                                 cugeo::proj::row_failure::outside_operation_domain,
                                 cugeo::proj::row_failure::none}));
  }

  std::array<double, 0> empty{};
  std::array<cugeo::proj::row_status, 0> empty_status{};
  transform.transform(make_io(empty, empty, empty, empty, empty_status));

  std::array<std::uint8_t, 1> input_bits{0b00000101};
  std::array<std::uint8_t, 1> output_bits{};
  transform.transform(make_io(
      longitude, latitude, easting, northing, status,
      cugeo::proj::input_validity(input_bits.data(), input_bits.size(), 0,
                              longitude.size()),
      cugeo::proj::output_validity(output_bits.data(), output_bits.size(), 0,
                               longitude.size())));
  assert(status[0] == cugeo::proj::row_status::ok);
  assert(status[1] == cugeo::proj::row_status::null_input);
  assert(status[2] == cugeo::proj::row_status::ok);
  assert((output_bits[0] & 0b00000111) == 0b00000101);
  assert(std::isnan(easting[1]));
  assert(std::isnan(northing[1]));

  const std::array<double, 3> mixed_longitude{3.0, 3.0, NAN};
  const std::array<double, 3> mixed_latitude{0.0, 91.0, 0.0};
  transform.transform(
      make_io(mixed_longitude, mixed_latitude, easting, northing, status));
  assert(status[0] == cugeo::proj::row_status::ok);
  assert(status[1] == cugeo::proj::row_status::out_of_domain);
  assert(status[2] == cugeo::proj::row_status::invalid_input);
  assert(std::isnan(easting[1]));
  assert(std::isnan(easting[2]));

  auto from_text = cugeo::proj::plan::from_crs("EPSG:4326", "EPSG:32631");
  from_text.ref().transform(make_io(longitude, latitude, easting, northing, status));

  bool saw_error = false;
  try {
    static_cast<void>(cugeo::proj::plan::from_epsg(4326, 4978));
  } catch (const cugeo::proj::error& value) {
    saw_error = true;
    assert(value.code() == cugeo::proj::error_code::unsupported);
    assert(std::string(value.what()).find("unsupported") != std::string::npos);
  }
  assert(saw_error);
  assert(transform.dimensions() == 2);
  assert(transform.record().find("\"operation\"") != std::string::npos);

  constexpr double semi_major = 6378137.0;
  const double semi_minor = semi_major * (1.0 - 1.0 / 298.257223563);
  auto geocentric = cugeo::proj::plan::from_crs("EPSG:4979", "EPSG:4978");
  assert(geocentric.dimensions() == 3);
  assert(geocentric.native_handle() == nullptr);
  assert(geocentric.explain().find("\"resolution\"") != std::string::npos);
  const std::array<double, 4> lon{0.0, 0.0, 0.0, 0.0};
  const std::array<double, 4> lat{0.0, 90.0, 0.0, 0.0};
  const std::array<double, 4> height{0.0, 0.0, 0.0, NAN};
  std::array<double, 4> x{};
  std::array<double, 4> y{};
  std::array<double, 4> z{};
  std::array<cugeo::proj::row_status, 4> status_3d{};
  std::array<cugeo::proj::row_failure, 4> failures{};
  std::array<std::uint8_t, 1> valid_3d{0b00001011};
  cugeo::proj::host_transform_io_3d io_3d{
      cugeo::proj::host_input_buffer(lon), cugeo::proj::host_input_buffer(lat),
      cugeo::proj::host_input_buffer(height), cugeo::proj::host_output_buffer(x),
      cugeo::proj::host_output_buffer(y), cugeo::proj::host_output_buffer(z),
      cugeo::proj::input_validity(valid_3d.data(), valid_3d.size(), 0, lon.size()),
      {}, cugeo::proj::status_buffer(status_3d), cugeo::proj::failure_buffer(failures)};
  geocentric.transform(io_3d);
  assert(std::abs(x[0] - semi_major) < 1.0e-6);
  assert(std::abs(z[1] - semi_minor) < 1.0e-6);
  assert(status_3d[2] == cugeo::proj::row_status::null_input);
  assert(failures[2] == cugeo::proj::row_failure::none);
  assert(status_3d[3] == cugeo::proj::row_status::invalid_input);
  assert(failures[3] == cugeo::proj::row_failure::invalid_input);
  assert(std::isnan(x[3]));

  io_3d.failure_causes = {};
  status_3d.fill(cugeo::proj::row_status::numerical_failure);
  geocentric.transform(io_3d);
  assert(status_3d[0] == cugeo::proj::row_status::ok);

  auto loaded = cugeo::proj::plan::from_record(geocentric.record());
  std::array<double, 4> loaded_x{};
  io_3d.out_x = cugeo::proj::host_output_buffer(loaded_x);
  loaded.transform(io_3d);
  assert(loaded_x[0] == x[0] && loaded_x[1] == x[1]);

  cugeo::proj::resolve_options at_epoch;
  at_epoch.epoch = 2006.0429245276637;
  auto selected = cugeo::proj::resolution::resolve("EPSG:4979", "EPSG:4978", at_epoch);
  assert(selected.dimensions() == 3);
  assert(selected.explain().find("\"decimal_year\":\"2006.0429245276637\"") !=
         std::string::npos);
  auto from_selected = cugeo::proj::plan::from_resolution(selected);
  assert(from_selected.record() == selected.record());
  auto native_order = cugeo::proj::plan::from_resolution(selected, cugeo::proj::axis_order::native);
  const std::array<double, 1> first{45.0};
  const std::array<double, 1> second{10.0};
  const std::array<double, 1> zero{0.0};
  std::array<double, 1> native_x{};
  std::array<double, 1> native_y{};
  std::array<double, 1> native_z{};
  std::array<cugeo::proj::row_status, 1> native_status{};
  native_order.transform(cugeo::proj::host_transform_io_3d{
      cugeo::proj::host_input_buffer(first), cugeo::proj::host_input_buffer(second),
      cugeo::proj::host_input_buffer(zero), cugeo::proj::host_output_buffer(native_x),
      cugeo::proj::host_output_buffer(native_y), cugeo::proj::host_output_buffer(native_z),
      {}, {}, cugeo::proj::status_buffer(native_status), {}});
  std::array<double, 1> xy_x{};
  std::array<double, 1> xy_y{};
  std::array<double, 1> xy_z{};
  from_selected.transform(cugeo::proj::host_transform_io_3d{
      cugeo::proj::host_input_buffer(second), cugeo::proj::host_input_buffer(first),
      cugeo::proj::host_input_buffer(zero), cugeo::proj::host_output_buffer(xy_x),
      cugeo::proj::host_output_buffer(xy_y), cugeo::proj::host_output_buffer(xy_z),
      {}, {}, cugeo::proj::status_buffer(native_status), {}});
  assert(native_x[0] == xy_x[0] && native_y[0] == xy_y[0] && native_z[0] == xy_z[0]);

  bool wrong_dimension = false;
  try {
    geocentric.transform(make_io(longitude, latitude, easting, northing, status));
  } catch (const cugeo::proj::error& value) {
    wrong_dimension = value.code() == cugeo::proj::error_code::invalid_argument;
  }
  assert(wrong_dimension);
  wrong_dimension = false;
  try {
    transform.transform(io_3d);
  } catch (const cugeo::proj::error& value) {
    wrong_dimension = value.code() == cugeo::proj::error_code::invalid_argument;
  }
  assert(wrong_dimension);

  const auto xy_utm = cugeo::proj::plan::from_crs("EPSG:4326", "EPSG:32631");
  const auto native_utm = cugeo::proj::plan::from_crs("EPSG:4326", "EPSG:32631", {},
                                                     cugeo::proj::axis_order::native);
  assert(xy_utm.native_handle() != nullptr);
  assert(native_utm.native_handle() == nullptr && native_utm.dimensions() == 2);
  const std::array<double, 1> utm_longitude{3.5}, utm_latitude{50.0};
  std::array<double, 1> xy_easting{}, xy_northing{}, native_easting{}, native_northing{};
  std::array<cugeo::proj::row_status, 1> utm_status{};
  xy_utm.transform(make_io(utm_longitude, utm_latitude, xy_easting, xy_northing, utm_status));
  assert(utm_status[0] == cugeo::proj::row_status::ok);
  utm_status.fill(cugeo::proj::row_status::numerical_failure);
  native_utm.transform(
      make_io(utm_latitude, utm_longitude, native_easting, native_northing, utm_status));
  assert(utm_status[0] == cugeo::proj::row_status::ok);
  assert(std::abs(native_easting[0] - xy_easting[0]) <= 1e-6 &&
         std::abs(native_northing[0] - xy_northing[0]) <= 1e-6);
  {
    const std::array<double, 3> latitudes{0.0, NAN, 0.0};
    const std::array<double, 3> longitudes{3.0, 3.0, 3.0};
    const std::array<std::uint8_t, 1> valid{0b00000011};
    std::array<double, 3> out_x{}, out_y{};
    std::array<std::uint8_t, 1> out_valid{};
    std::array<cugeo::proj::row_status, 3> statuses{};
    std::array<cugeo::proj::row_failure, 3> causes{};
    for (const bool with_causes : {false, true}) {
      causes.fill(cugeo::proj::row_failure::grid_nodata);
      statuses.fill(cugeo::proj::row_status::numerical_failure);
      out_valid.fill(0xff);
      out_x.fill(0.0);
      out_y.fill(0.0);
      auto io = make_io(
          latitudes, longitudes, out_x, out_y, statuses,
          cugeo::proj::input_validity(valid.data(), valid.size(), 0, latitudes.size()),
          cugeo::proj::output_validity(out_valid.data(), out_valid.size(), 0,
                                       latitudes.size()));
      if (with_causes) io.failure_causes = cugeo::proj::failure_buffer(causes);
      native_utm.transform(io);
      assert((statuses == std::array{cugeo::proj::row_status::ok,
                                     cugeo::proj::row_status::invalid_input,
                                     cugeo::proj::row_status::null_input}));
      assert((out_valid[0] & 0b00000111) == 0b00000011);
      assert(std::hypot(out_x[0] - 500000.0, out_y[0]) <= 1.0e-6);
      for (std::size_t row = 1; row < latitudes.size(); ++row) {
        assert(std::isnan(out_x[row]) && std::isnan(out_y[row]));
      }
      if (with_causes) {
        assert((causes == std::array{cugeo::proj::row_failure::none,
                                     cugeo::proj::row_failure::invalid_input,
                                     cugeo::proj::row_failure::none}));
      } else {
        for (const auto cause : causes) assert(cause == cugeo::proj::row_failure::grid_nodata);
      }
    }
  }

  wrong_dimension = false;
  try {
    native_utm.transform(io_3d);
  } catch (const cugeo::proj::error& value) {
    wrong_dimension = value.code() == cugeo::proj::error_code::invalid_argument;
  }
  assert(wrong_dimension);

  bool rejected_crs = false;
  try {
    static_cast<void>(cugeo::proj::resolution::resolve("EPSG:4979\"\\\n", "EPSG:4978"));
  } catch (const cugeo::proj::error& value) {
    rejected_crs = value.code() == cugeo::proj::error_code::invalid_crs &&
                   std::string(value.what()).find("EPSG:4979\"\\\n") != std::string::npos;
  }
  assert(rejected_crs);

  cugeo_proj_resolution* rectangle_selection = nullptr;
  auto rectangle_error = cugeo::proj::detail::native_error();
  cugeo::proj::detail::throw_error(cugeo_proj_resolution_create(
      R"({"source":"EPSG:4326","target":"EPSG:4326"})", 0, 0, nullptr,
      &rectangle_selection, &rectangle_error), rectangle_error);
  cugeo_proj_host_transform* rectangle_host = nullptr;
  cugeo::proj::detail::throw_error(cugeo_proj_host_transform_create(
      rectangle_selection, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY, 0, 0, nullptr,
      &rectangle_host, &rectangle_error), rectangle_error);
  cugeo_proj_resolution_release(rectangle_selection);
  cugeo::proj::certify_rectangle(rectangle_host, {3, 45, 4, 46});
  cugeo::proj::certify_rectangle(rectangle_host, {3, 45, 3, 45});
  assert(thrown_code([&] {
    cugeo::proj::certify_rectangle(rectangle_host, {3, 45, 4, 90});
  }) == cugeo::proj::error_code::unsupported);
  assert(thrown_code([&] {
    cugeo::proj::certify_rectangle(rectangle_host, {4, 45, 3, 46});
  }) == cugeo::proj::error_code::invalid_argument);
  auto inverse_host = cugeo::proj::prepare_inverse(rectangle_host);
  auto owned_inverse = std::move(inverse_host);
  assert(!inverse_host && owned_inverse);
  cugeo_proj_host_transform_release(rectangle_host);
  cugeo::proj::certify_rectangle(owned_inverse.get(), {3, 45, 4, 46});
  auto inverse_twice = cugeo::proj::prepare_inverse(owned_inverse.get());
  owned_inverse.reset();
  cugeo::proj::certify_rectangle(inverse_twice.get(), {3, 45, 3, 45});
  assert(thrown_code([] {
    static_cast<void>(cugeo::proj::prepare_inverse(nullptr));
  }) == cugeo::proj::error_code::invalid_argument);
  assert(thrown_code([] {
    cugeo::proj::certify_rectangle(nullptr, {3, 45, 4, 46});
  }) == cugeo::proj::error_code::invalid_argument);

  return 0;
}
