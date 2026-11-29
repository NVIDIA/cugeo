// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/raster/raster.hpp>
#include <cugeo/raster/jpeg2000.hpp>
#include <cugeo/raster/extensions/sentinel2/physical.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <new>
#include <random>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace allocation_probe {
bool enabled = false;
std::size_t calls = 0;
}  // namespace allocation_probe

void *operator new(std::size_t size) {
  if (allocation_probe::enabled) {
    ++allocation_probe::calls;
  }
  if (void *pointer = std::malloc(size == 0 ? 1 : size)) {
    return pointer;
  }
  throw std::bad_alloc();
}

void *operator new[](std::size_t size) { return ::operator new(size); }

void operator delete(void *pointer) noexcept { std::free(pointer); }
void operator delete[](void *pointer) noexcept { std::free(pointer); }
void operator delete(void *pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void *pointer, std::size_t) noexcept {
  std::free(pointer);
}

namespace {

void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << "C++ facade check failed: " << message << '\n';
    std::exit(1);
  }
}

void check_sampling_policies() {
  using namespace cugeo::raster;
  const std::array<std::uint16_t, 6> input{0, 20, 0, 0, 30, 40};
  const auto source = raster_view<const std::uint16_t>::packed_bip(
      input.data(), input.size(), 3, 1, 2);
  for (const auto nodata : {nodata_policy::any_band, nodata_policy::all_bands}) {
    for (const auto invalid : {invalid_output_policy::fill,
                               invalid_output_policy::preserve}) {
      std::array<std::uint16_t, 6> output{71, 72, 73, 74, 75, 76};
      std::array<std::uint8_t, 3> status{9, 9, 9};
      auto plan = affine_warp::create<std::uint16_t>(
          3, 1, 3, 1, 2, {0, 1, 0, 0, 0, 1}, interpolation::nearest,
          0, 30, nodata, invalid);
      plan.execute(source, raster_view<std::uint16_t>::packed_bip(
          output.data(), output.size(), 3, 1, 2), {}, {},
          {status.data(), status.size()});
      auto expected = input;
      const auto prior = std::array<std::uint16_t, 6>{71, 72, 73, 74, 75, 76};
      for (std::size_t pixel = 0; pixel < 3; ++pixel) {
        const bool invalid_pixel = nodata == nodata_policy::any_band ?
            input[2*pixel] == 0 || input[2*pixel+1] == 0 :
            input[2*pixel] == 0 && input[2*pixel+1] == 0;
        require(status[pixel] == (invalid_pixel ? CUGEO_RASTER_PIXEL_SOURCE_NODATA :
                                                 CUGEO_RASTER_PIXEL_VALID),
                "sampling policy status mismatch");
        if (invalid_pixel) {
          for (std::size_t band = 0; band < 2; ++band)
            expected[2*pixel+band] = invalid == invalid_output_policy::preserve ?
                prior[2*pixel+band] : 30;
        }
      }
      require(output == expected, "sampling policy pixels mismatch");
    }
  }
}

template <typename Function>
void expect_error(cugeo::raster::error_code expected, Function &&function) {
  try {
    function();
  } catch (const cugeo::raster::error &caught) {
    require(caught.code() == expected, "exception retained the wrong error code");
    require(caught.system_code() == cugeo::raster::make_error_code(expected),
            "exception retained the wrong std::error_code");
    require(std::string(caught.what()).empty() == false,
            "exception lost its diagnostic message");
    return;
  }
  require(false, "expected a cugeo::raster::error");
}

}  // namespace

int main(int argc, char **argv) {
  check_sampling_policies();
  static_assert(!std::is_copy_constructible<cugeo::raster::dataset>::value,
                "dataset must be move-only");
  static_assert(std::is_nothrow_move_constructible<cugeo::raster::dataset>::value,
                "dataset move must be noexcept");
  static_assert(std::is_nothrow_destructible<cugeo::raster::dataset>::value,
                "dataset destruction must be noexcept");
  static_assert(
      std::is_standard_layout<cugeo::raster::raster_view_mut<std::uint16_t>>::value,
      "views are interop-friendly records");
  static_assert(
      std::is_trivially_copyable<
          cugeo::raster::raster_view_mut<std::uint16_t>>::value,
      "views do not own caller storage");
  static_assert(std::is_same<cugeo::raster::read_request,
                             cugeo_raster_read_request_v1>::value,
                "read requests must be native C records");
  static_assert(std::is_same<cugeo::raster::read_request_spec,
                             cugeo_raster_read_request_spec_v1>::value,
                "read request specs must be native C records");
  static_assert(std::is_error_code_enum<cugeo::raster::error_code>::value,
                "cugeo-raster errors must integrate with std::error_code");
  static_assert(std::is_same<cugeo::raster::io::read_policy,
                             cugeo::raster::read_policy>::value,
                "advanced read policy must alias the portable owner");
  static_assert(std::is_same<cugeo::raster::io::read_batch_plan,
                             cugeo::raster::read_batch_plan>::value,
                "advanced batch plan must not add another owner");
  static_assert(std::is_same<cugeo::raster::io::read_cancellation,
                             cugeo::raster::read_cancellation>::value,
                "advanced cancellation must not add another owner");
  static_assert(!std::is_copy_constructible_v<cugeo::raster::io::jpeg2000::source>);
  static_assert(
      !std::is_copy_constructible_v<cugeo::raster::io::jpeg2000::prepared>);
  static_assert(
      !std::is_copy_constructible_v<cugeo::raster::io::jpeg2000::execution>);

  const std::error_code standard_error = cugeo::raster::error_code::io_error;
  require(std::string(standard_error.category().name()) == "cugeo-raster" &&
              standard_error.message() == "I/O error",
          "std::error_code integration mismatch");

  require(argc == 2, "expected the TIFF fixture path");
  const std::string path(argv[1]);

  expect_error(cugeo::raster::error_code::invalid_argument,
               [] { (void)cugeo::raster::window(0, 0, 0, 1); });
  expect_error(cugeo::raster::error_code::invalid_argument,
               [] { (void)cugeo::raster::cuda_context_ref(0); });
  for (std::uintptr_t stream = 0; stream <= 2; ++stream) {
    require(cugeo::raster::cuda_stream_ref(stream).native_handle() == stream,
            "CUDA default-stream reference mismatch");
  }
  expect_error(cugeo::raster::error_code::io_error, [] {
    (void)cugeo::raster::dataset::open("/a/cugeo/raster/path/that/does/not/exist.tif");
  });

  cugeo::raster::dataset opened = cugeo::raster::dataset::open(path);
  cugeo::raster::dataset dataset = std::move(opened);
  require(!opened.is_open(), "dataset move left two apparent owners");
  require(dataset.is_open(), "open dataset has no handle");
  const cugeo::raster::dataset_info dataset_info = dataset.info();
  require(dataset_info.container == CUGEO_RASTER_CONTAINER_CLASSIC_TIFF,
          "typed container metadata mismatch");
  require(dataset_info.image_count == 1, "typed image count mismatch");
  require(dataset.path() == path, "typed path copy-out mismatch");

  const cugeo::raster::image_info image = dataset.image(0);
  require(image.width == 1001 && image.height == 1001 && image.bands == 3,
          "typed image shape mismatch");
  require(image.sample_type == CUGEO_RASTER_SAMPLE_UINT16,
          "typed sample metadata mismatch");
  const cugeo::raster::georeference georeference = dataset.georeference_info();
  require(georeference.has_transform == 1 && georeference.has_epsg == 1 &&
              georeference.epsg == 32631,
          "typed georeference mismatch");
  require(georeference.transform[0] == 590520.0 &&
              georeference.transform[1] == 10.0 &&
              georeference.transform[5] == -10.0,
          "typed affine georeference mismatch");
  require(dataset.bands(0).size() == 3, "band metadata count mismatch");
  require(dataset.geo_keys().empty() == false, "GeoTIFF key copy-out was empty");
  require(dataset.crs_text().empty() == false, "CRS text copy-out was empty");

  const cugeo::raster::window requested(10, 20, 3, 2);
  constexpr std::array<std::uint16_t, 18> expected = {
      809, 555, 335, 816, 554, 329, 815, 556, 341,
      803, 555, 330, 801, 550, 331, 791, 543, 333};
  std::array<std::uint16_t, 18> scalar_pixels{};
  const auto scalar_view = cugeo::raster::raster_view_mut<std::uint16_t>::packed_bip(
      std::span<std::uint16_t>(scalar_pixels), 3, 2, 3);
  require(scalar_view.data == scalar_pixels.data(),
          "view changed caller memory identity");
  const cugeo::raster::read_plan scalar_plan =
      dataset.plan_read(0, requested, scalar_view);
  require(scalar_plan.executable == 1 &&
              scalar_plan.backend == CUGEO_RASTER_IO_BACKEND_NATIVE_TIFF &&
              scalar_plan.destination_layout == CUGEO_RASTER_LAYOUT_BIP &&
              scalar_plan.sample_type == CUGEO_RASTER_SAMPLE_UINT16,
          "typed scalar read plan mismatch");
  dataset.read_into(0, requested, scalar_view);
  require(scalar_pixels == expected, "scalar read disagreed with exact oracle");

  cugeo::raster::read_geometry_request converted_geometry{};
  converted_geometry.abi_size = sizeof(converted_geometry);
  converted_geometry.window[0] = 10;
  converted_geometry.window[1] = 20;
  converted_geometry.window[2] = 3;
  converted_geometry.window[3] = 2;
  converted_geometry.image_width = image.width;
  converted_geometry.image_height = image.height;
  std::array<double, 18> converted_pixels{};
  const auto converted_receipt = dataset.read_window_into(0, converted_geometry,
      cugeo::raster::interpolation::nearest, {},
      cugeo::raster::raster_view<double>::packed_bip(
          converted_pixels.data(), converted_pixels.size(), 3, 2, 3));
  require(converted_receipt.output_bytes == sizeof(converted_pixels),
          "converted output byte accounting mismatch");
  require(converted_receipt.sampling_executed == 0,
          "storage conversion executed an unnecessary sampler");
  for (std::size_t i = 0; i < expected.size(); ++i)
    require(converted_pixels[i] == static_cast<double>(expected[i]),
            "converted scalar read disagreed with exact oracle");


  std::array<std::uint16_t, 18> first{};
  std::array<std::uint16_t, 18> second{};
  const auto first_view = cugeo::raster::raster_view_mut<std::uint16_t>::packed_bip(
      first.data(), first.size(), 3, 2, 3);
  const auto second_view = cugeo::raster::raster_view_mut<std::uint16_t>::packed_bip(
      second.data(), second.size(), 3, 2, 3);
  const std::vector<cugeo::raster::read_request_spec> specifications = {
      cugeo::raster::make_read_request_spec(901, 0, requested, first_view),
      cugeo::raster::make_read_request_spec(902, 0, requested, second_view),
  };
  cugeo::raster::io::read_policy policy;
  policy.select_backend(cugeo::raster::io::backend_policy::native_tiff);
  require(policy.selected_backend() ==
              cugeo::raster::io::backend_policy::native_tiff &&
              policy.backend == CUGEO_RASTER_READ_BACKEND_NATIVE_TIFF,
          "typed backend policy did not preserve the native value");
  allocation_probe::calls = 0;
  allocation_probe::enabled = true;
  cugeo::raster::read_batch_plan planned = dataset.plan_reads(specifications, policy);
  allocation_probe::enabled = false;
  require(allocation_probe::calls == 0,
          "plan_reads allocated or copied a C++ specification array");
  cugeo::raster::read_batch_plan batch_plan = std::move(planned);
  require(!planned.is_open(), "batch plan move left two apparent owners");
  require(batch_plan.info().request_count == 2, "batch plan count mismatch");
  const auto worker_decision = batch_plan.worker_decision();
  require(worker_decision.selection ==
              CUGEO_RASTER_READ_WORKERS_AUTOMATIC_SMALL_OUTPUT &&
              worker_decision.worker_count == batch_plan.info().worker_count &&
              worker_decision.automatic_threshold_bytes == 32u * 1024u * 1024u,
          "batch worker decision mismatch");

  std::vector<cugeo::raster::read_request> requests = {
      cugeo::raster::make_read_request(901, 0, requested, first_view),
      cugeo::raster::make_read_request(902, 0, requested, second_view),
  };

  std::array<cugeo::raster::read_result, 2> too_small_results{};
  for (auto &result : too_small_results) {
    result.abi_size = sizeof(result);
  }
  cugeo::raster::read_batch_receipt capacity_receipt{};
  expect_error(cugeo::raster::error_code::buffer_error, [&] {
    batch_plan.read_many_into(requests.data(), requests.size(),
                              too_small_results.data(), 1, capacity_receipt);
  });
  require(capacity_receipt.abi_size == sizeof(capacity_receipt) &&
              capacity_receipt.request_count == 0,
          "capacity failure did not preserve the typed receipt");

  for (auto &result : too_small_results) {
    result.request_id = UINT64_MAX;
  }
  capacity_receipt.plan_id = UINT64_MAX;
  expect_error(cugeo::raster::error_code::buffer_error, [&] {
    batch_plan.read_many_into(requests.data(), UINT64_MAX,
                              too_small_results.data(),
                              too_small_results.size(), capacity_receipt);
  });
  require(capacity_receipt.abi_size == sizeof(capacity_receipt) &&
              capacity_receipt.plan_id == 0,
          "huge-count preflight did not initialize the receipt first");
  require(too_small_results[0].request_id == UINT64_MAX &&
              too_small_results[1].request_id == UINT64_MAX,
          "huge-count preflight modified result sentinels");

  cugeo::raster::io::read_cancellation cancellation;
  cugeo::raster::io::read_cancellation moved_cancellation =
      std::move(cancellation);
  require(!cancellation.is_open(),
          "cancellation move left two apparent owners");
  moved_cancellation.cancel();
  const cugeo::raster::read_batch_outcome cancelled =
      batch_plan.read_many(requests, &moved_cancellation);
  require(cancelled.receipt.completion == CUGEO_RASTER_READ_BATCH_CANCELLED &&
              cancelled.results.size() == 2,
          "pre-cancelled batch receipt mismatch");
  require(cancelled.results[0].request_id == 901 &&
              cancelled.results[1].request_id == 902 &&
              cancelled.results[0].status == CUGEO_RASTER_READ_CANCELLED &&
              cancelled.results[1].status == CUGEO_RASTER_READ_CANCELLED,
          "cancelled results lost input order or IDs");
  moved_cancellation.close();
  require(!moved_cancellation.is_open(), "cancellation close failed");

  dataset.close();
  require(!dataset.is_open(), "dataset close failed");
  expect_error(cugeo::raster::error_code::invalid_argument,
               [&] { (void)dataset.info(); });

  std::array<cugeo::raster::read_result, 2> direct_results{};
  for (auto &result : direct_results) {
    result.abi_size = sizeof(result);
  }
  cugeo::raster::read_batch_receipt direct_receipt{};
  allocation_probe::calls = 0;
  allocation_probe::enabled = true;
  batch_plan.read_many_into(requests.data(), requests.size(),
                            direct_results.data(), direct_results.size(),
                            direct_receipt);
  allocation_probe::enabled = false;
  require(allocation_probe::calls == 0,
          "read_many_into allocated or copied a C++ request array");
  require(direct_results[0].request_id == 901 &&
              direct_results[1].request_id == 902,
          "direct native request storage lost request order");

  cugeo::raster::read_batch_outcome completed;
  allocation_probe::calls = 0;
  allocation_probe::enabled = true;
  completed = batch_plan.read_many(requests);
  allocation_probe::enabled = false;
  require(allocation_probe::calls == 1,
          "read_many must allocate only its exact result vector");
  require(completed.receipt.completion == CUGEO_RASTER_READ_BATCH_COMPLETE &&
              completed.receipt.request_count == 2 &&
              completed.receipt.completed_requests == 2,
          "completed batch receipt mismatch");
  require(completed.results[0].request_id == 901 &&
              completed.results[1].request_id == 902 &&
              completed.results[0].status == CUGEO_RASTER_READ_COMPLETED &&
              completed.results[1].status == CUGEO_RASTER_READ_COMPLETED,
          "completed results lost input order or IDs");
  require(first == expected && second == expected,
          "batch output disagreed with exact oracle");

  std::array<std::uint16_t, 18> warped{};
  std::array<std::uint8_t, 6> status{};
  const auto source_view = cugeo::raster::raster_view<const std::uint16_t>::packed_bip(
      scalar_pixels.data(), scalar_pixels.size(), 3, 2, 3);
  const auto warped_view = cugeo::raster::raster_view_mut<std::uint16_t>::packed_bip(
      warped.data(), warped.size(), 3, 2, 3);
  cugeo::raster::affine_warp warp = cugeo::raster::affine_warp::create<std::uint16_t>(
      3, 2, 3, 2, 3, {0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
  warp.execute(source_view, warped_view, {}, {}, {status.data(), status.size()});
  require(warped == expected, "identity affine warp disagreed with oracle");
  for (std::uint8_t value : status) {
    require(value == CUGEO_RASTER_PIXEL_VALID, "identity warp status was not valid");
  }
  cugeo::raster::affine_warp moved_warp = std::move(warp);
  require(!warp.is_open() && moved_warp.is_open(), "warp move lost ownership");
  moved_warp.close();
  moved_warp.close();
  expect_error(cugeo::raster::error_code::invalid_argument, [&] {
    moved_warp.execute(source_view, warped_view);
  });

  batch_plan.close();
  batch_plan.close();
  expect_error(cugeo::raster::error_code::invalid_argument,
               [&] { (void)batch_plan.info(); });

  auto jpeg2000 = cugeo::raster::io::jpeg2000::source::open(
      "tests/data/jpeg2000/raw_u8_c1.j2k");
  const auto jpeg2000_info = jpeg2000.image_info();
  require(jpeg2000_info.width == 32 && jpeg2000_info.height == 24 &&
              jpeg2000_info.components == 1 &&
              jpeg2000_info.dtype == CUGEO_RASTER_UINT8,
          "typed JPEG2000 source metadata mismatch");
  cugeo::raster::io::jpeg2000::prepare_options jpeg2000_options(
      cugeo::raster::cuda_context_ref(1), cugeo::raster::cuda_stream_ref(3),
      1024 * 1024);
  expect_error(cugeo::raster::error_code::invalid_argument, [&] {
    jpeg2000_options.with_band_indexes({});
  });
  auto selected_options = jpeg2000_options;
  selected_options.with_band_indexes(std::array<std::uint32_t, 2>{1, 1});
  {
    const auto other = std::move(selected_options);
    require(other.native().band_index_count == 2 &&
                other.native().band_indexes[1] == 1,
            "JPEG2000 selection ownership was lost");
  }
  require(selected_options.native().band_index_count == 2 &&
              selected_options.native().band_indexes[0] == 1,
          "JPEG2000 options copies must keep borrowed indexes live");
  cugeo::raster::io::jpeg2000::prepare_receipt jpeg2000_receipt{};
  jpeg2000_receipt.abi_size = sizeof(jpeg2000_receipt);
  expect_error(cugeo::raster::error_code::unsupported, [&] {
    (void)cugeo::raster::io::jpeg2000::prepared::create(
        jpeg2000, jpeg2000_options, nullptr, nullptr, &jpeg2000_receipt);
  });
  require(jpeg2000_receipt.backend_policy ==
                  CUGEO_RASTER_JPEG2000_BACKEND_DIRECT_NVJPEG2000 &&
              jpeg2000_receipt.first_rejection ==
                  CUGEO_RASTER_JPEG2000_REJECTION_BACKEND_UNAVAILABLE,
          "feature-absent JPEG2000 receipt lost its typed rejection");
  jpeg2000.close();

  static_assert(!std::is_copy_constructible_v<cugeo::raster::io::sentinel2::product>);
  cugeo::raster::io::jpeg2000::source band_source;
  {
    auto product = cugeo::raster::io::sentinel2::product::open(
        "tests/data/sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE");
    const auto root = product.root();
    require(root == std::filesystem::canonical(
                        "tests/data/sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE").string(),
            "Sentinel-2 canonical root mismatch");
    auto xml_product = cugeo::raster::io::sentinel2::product::open(
        root + "/MTD_MSIL1C.xml");
    require(xml_product.root() == root, "Sentinel-2 XML root mismatch");
    xml_product.close();
    expect_error(cugeo::raster::error_code::invalid_argument,
                 [&] { (void)xml_product.root(); });
    const auto product_info = product.product_info();
    require(product_info.level == CUGEO_RASTER_SENTINEL2_LEVEL_L1C &&
                product_info.has_epsg == 1 &&
                product_info.epsg == 32619 &&
                product_info.baseline_major == 5 &&
                product_info.baseline_minor == 12 &&
                product_info.band_count == 4 &&
                product_info.missing_band_count == 1,
            "Sentinel-2 product metadata mismatch");
    const auto bands = product.bands();
    require(bands.size() == 4 && std::string(bands[2].name) == "B03" &&
                bands[2].present == 0 && bands[1].resolution_metres == 10,
            "Sentinel-2 band descriptors mismatch");
    require(product.band_path(1) == "GRANULE/G/IMG_DATA/T_B02.jp2",
            "Sentinel-2 band path mismatch");
    auto view = product.open_band("B05");
    require(view.metadata.width == 6 && view.metadata.height == 3 &&
                view.metadata.has_epsg == 1 && view.metadata.epsg == 32619 &&
                view.metadata.has_transform == 1 &&
                view.metadata.transform[1] == 20.0 &&
                view.metadata.has_quantification == 1 &&
                view.metadata.quantification == 10000.0 &&
                view.metadata.has_nodata == 1 &&
                view.metadata.source_offset_state == CUGEO_RASTER_SENTINEL2_SOURCE_OFFSET_NUMERIC &&
                view.metadata.source_offset_value == -1000.0 &&
                view.metadata.has_conversion == 1 && view.metadata.scale == 1e-4 &&
                view.metadata.offset == -0.1,
            "Sentinel-2 band metadata mismatch");
    expect_error(cugeo::raster::error_code::io_error,
                 [&] { (void)product.open_band("B03"); });
    expect_error(cugeo::raster::error_code::invalid_argument,
                 [&] { (void)product.open_band("B02", 20); });
    band_source = std::move(view.source);
  }
  require(band_source.image_info().width == 6,
          "Sentinel-2 band source did not outlive its product");
  band_source.close();

  {
    namespace safe = cugeo::raster::io::sentinel2;
    auto product = safe::product::open("tests/data/sentinel2_safe/SUBDATASETS/L2A.SAFE");
    const auto assets = product.assets();
    require(assets.size() == 11 && assets[0].kind == safe::asset_kind::tci &&
                assets[0].present && assets[0].resolution_metres == 10,
            "Sentinel-2 TCI descriptor mismatch");
    const auto groups = product.subdatasets();
    require(groups.size() == 4, "L2A subdataset discovery mismatch");
    auto view = product.open_asset(safe::asset_kind::tci);
    auto scl = product.open_asset(safe::asset_kind::scl, 20);
    auto wvp = product.open_asset(safe::asset_kind::wvp, 60);
    product.close();
    auto group = safe::subdataset::open(groups.back());
    require(group.info().sample_type == CUGEO_RASTER_SAMPLE_UINT8,
            "Sentinel-2 TCI group should have native UInt8 samples");
    require(view.metadata.epsg == 32619 && view.metadata.resolution_metres == 10 &&
                view.source.image_info().components == 3,
            "Sentinel-2 TCI source and grid should outlive the product");
    require(scl.metadata.has_nodata == 1 && scl.metadata.nodata == 0 &&
                scl.source.image_info().precision == 8 &&
                scl.details.domains.size() == 1 &&
                scl.details.domains.front().name == "SCENE_CLASSIFICATION" &&
                std::ranges::any_of(scl.details.domains.front().items, [](const auto &item) {
                  return item.key == "6" && item.value == "SC_WATER";
                }),
            "Sentinel-2 SCL source and class metadata should outlive the product");
    require(wvp.metadata.has_quantification == 1 && wvp.metadata.quantification == 1000.0 &&
                wvp.source.image_info().components == 1 &&
                wvp.details.domains.size() == 1 && wvp.details.domains.front().name.empty() &&
                std::ranges::any_of(wvp.details.domains.front().items, [](const auto &item) {
                  return item.key == "UNITS" && item.value == "cm";
                }),
            "Sentinel-2 WVP source and unit metadata should outlive the product");
  }

  {
    namespace safe = cugeo::raster::io::sentinel2;
    auto catalog = safe::product::open("tests/data/sentinel2_safe/SUBDATASETS/L1C.SAFE");
    require(catalog.processing_baseline() == "05.13", "Sentinel-2 product baseline mismatch");
    const auto ids = catalog.subdatasets();
    require(ids.size() == 4 && ids.front().selector == CUGEO_RASTER_SENTINEL2_SUBDATASET_10M,
            "Sentinel-2 typed discovery order mismatch");
    catalog.close();
    auto group = safe::subdataset::open(ids.front());
    require(group.info().band_count == 4, "Sentinel-2 reopened group changed its band count");
    require(group.processing_baseline() == "05.13", "Sentinel-2 group baseline mismatch");
    (void)group.metadata();
    const std::size_t indexes[] = {3, 3};
    auto selected = group.select_bands(indexes);
    group.close();
    expect_error(cugeo::raster::error_code::invalid_argument,
                 [&] { (void)group.processing_baseline(); });
    require(std::string(selected.band(1).name) == "B02",
            "Sentinel-2 selected band did not outlive its group");
  }

  {
    auto product = cugeo::raster::io::sentinel2::product::open(
        "tests/data/sentinel2_safe/L1B_SYNTHETIC");
    require(product.product_info().level == CUGEO_RASTER_SENTINEL2_LEVEL_L1B &&
                product.product_info().has_epsg == 0 &&
                product.source_text("DETECTOR_ID") == "01" &&
                product.source_text("RASTER_CS_TYPE") == "POINT" &&
                product.source_text("missing").empty(), "L1B catalog source metadata mismatch");
    auto view = product.open_band("B10");
    require(view.metadata.width == 261 && view.metadata.height == 8 &&
                view.metadata.has_epsg == 0 && view.metadata.has_transform == 0 &&
                view.metadata.has_quantification == 0 && view.metadata.has_conversion == 0 &&
                view.metadata.pixel_interpretation == 2 &&
                view.metadata.source_offset_state == CUGEO_RASTER_SENTINEL2_SOURCE_OFFSET_ABSENT,
            "L1B source facts mismatch");
    product.close();
    require(view.source.image_info().precision == 13, "L1B source lifetime mismatch");
  }

  {
    struct temporary_safe {
      std::filesystem::path root = std::filesystem::temp_directory_path() /
          ("cugeo-raster-radiometry-" + std::to_string(std::random_device{}()) + ".SAFE");
      ~temporary_safe() {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
      }
    } fixture;
    std::filesystem::copy("tests/data/sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE",
                          fixture.root, std::filesystem::copy_options::recursive);
    const auto xml_path = fixture.root / "MTD_MSIL1C.xml";
    std::ifstream input(xml_path);
    const std::string original((std::istreambuf_iterator<char>(input)),
                               std::istreambuf_iterator<char>());
    input.close();
    const std::string entry = "<RADIO_ADD_OFFSET band_id=\"1\">-1000</RADIO_ADD_OFFSET>";
    for (const auto &value : std::array<std::string, 5>{"-1000", "0", "", "Not applicable", "1e308"}) {
      auto xml = original;
      const auto replacement = value.empty() ? std::string{} :
          "<RADIO_ADD_OFFSET band_id=\"1\">" + value + "</RADIO_ADD_OFFSET>";
      xml.replace(xml.find(entry), entry.size(), replacement);
      if (value == "1e308") {
        const auto position = xml.find(">10000</QUANTIFICATION_VALUE>");
        xml.replace(position, std::string(">10000</QUANTIFICATION_VALUE>").size(),
                    ">0.1</QUANTIFICATION_VALUE>");
      }
      std::ofstream output(xml_path);
      output << xml;
      output.close();
      auto product = cugeo::raster::io::sentinel2::product::open(fixture.root.string());
      auto view = product.open_band("B02");
      auto unrelated = product.open_band("B05");
      require(unrelated.metadata.source_offset_state == CUGEO_RASTER_SENTINEL2_SOURCE_OFFSET_NUMERIC &&
                  unrelated.metadata.source_offset_value == -1000,
              "unrelated source offset changed");
      product.close();
      const auto &metadata = view.metadata;
      const auto state = value.empty() ? CUGEO_RASTER_SENTINEL2_SOURCE_OFFSET_ABSENT :
          value == "Not applicable" ? CUGEO_RASTER_SENTINEL2_SOURCE_OFFSET_NOT_APPLICABLE :
          CUGEO_RASTER_SENTINEL2_SOURCE_OFFSET_NUMERIC;
      require(metadata.source_offset_state == static_cast<std::uint32_t>(state),
              "source offset state mismatch");
      if (state == CUGEO_RASTER_SENTINEL2_SOURCE_OFFSET_NUMERIC) {
        require(metadata.source_offset_value == std::stod(value), "source offset payload mismatch");
      }
      const bool converted = value == "-1000" || value == "0";
      require(metadata.has_conversion == (converted ? 1U : 0U), "conversion presence mismatch");
      if (converted) {
        require(metadata.scale == 0.0001 && metadata.offset == std::stod(value) / 10000,
                "conversion coefficients mismatch");
      }
      require(view.source.image_info().width == 12, "uncalibrated source lifetime mismatch");
    }
  }

  std::cout << "C++20 facade metadata/read-many/affine oracle passed\n";
  return 0;
}
