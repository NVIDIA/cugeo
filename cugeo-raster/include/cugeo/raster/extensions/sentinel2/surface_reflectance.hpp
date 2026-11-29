// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cugeo/raster/error.hpp>

namespace cugeo::raster::extensions::sentinel2::surface_reflectance {

/** Synchronous Float32 CUDA inversion with dimensionless, broadcast fields.
 * Views and stream follow cugeo_raster_toa_to_surface_cuda's contract. */
inline void toa_to_surface_cuda(
    const cugeo_raster_raster &toa, const cugeo_raster_raster &path,
    const cugeo_raster_raster &transmission, const cugeo_raster_raster &albedo,
    const cugeo_raster_raster &output, std::uintptr_t stream) {
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  detail::check(cugeo_raster_toa_to_surface_cuda(
                    &toa, &path, &transmission, &albedo, &output, stream, &error),
                error, "surface reflectance failed");
}

/** Decode and upload an external band table into caller-owned [7168,6] CUDA storage. */
inline void upload_sen2cor_lut(std::span<const std::uint8_t> bytes,
                              std::uint32_t band, std::uint32_t resolution,
                              const cugeo_raster_raster &output, std::uintptr_t stream) {
  auto error = detail::error_record();
  detail::check(cugeo_raster_sen2cor_lut_upload(bytes.data(), bytes.size(), band,
                resolution, &output, stream, &error), error, "LUT upload failed");
}

/** Sample five coordinate fields into six disjoint SI radiative fields. */
inline void sample_sen2cor_lut(const cugeo_raster_raster &table,
                              const std::array<cugeo_raster_raster, 5> &coordinates,
                              const std::array<cugeo_raster_raster, 6> &output,
                              std::uintptr_t stream) {
  auto error = detail::error_record();
  detail::check(cugeo_raster_sen2cor_lut_sample_cuda(&table, coordinates.data(),
                output.data(), stream, &error), error, "LUT sampling failed");
}

/** Normalize path/diffuse/beam/albedo/solar fields into path/transmission/albedo. */
inline void normalize_radiative_terms(const std::array<cugeo_raster_raster, 5> &input,
                                     const std::array<cugeo_raster_raster, 3> &output,
                                     double irradiance, std::uintptr_t stream) {
  auto error = detail::error_record();
  detail::check(cugeo_raster_radiative_terms_normalize_cuda(input.data(), output.data(),
                irradiance, stream, &error), error, "Radiative normalization failed");
}

/** Encode physical reflectance into UInt16 counts with ties-to-even rounding. */
inline void encode_l2a_cuda(const cugeo_raster_raster &surface,
                           const cugeo_raster_raster &output, double quantification,
                           double offset, std::uintptr_t stream) {
  auto error = detail::error_record();
  detail::check(cugeo_raster_encode_l2a_cuda(&surface, &output, quantification,
                offset, stream, &error), error, "L2A encoding failed");
}

/** Query the exact byte capacity for caller-owned DDV scratch storage. */
inline std::size_t ddv_workspace_bytes(std::size_t width,std::size_t height,double pixel_size_m) {
  auto error = detail::error_record(); std::size_t bytes = 0;
  detail::check(cugeo_raster_ddv_workspace_bytes(width,height,pixel_size_m,&bytes,&error),error,"DDV workspace query failed");
  return bytes;
}

/** Retrieve VIS and support; counts/statistics follow the C ABI ordering. */
inline void retrieve_ddv_cuda(const std::array<cugeo_raster_raster,2> &tables,
    const std::array<cugeo_raster_raster,7> &source,
    const std::array<cugeo_raster_raster,3> &destination,
    const std::array<double,4> &parameters, std::array<std::uint64_t,4> &counts,
    std::array<double,5> &statistics,std::uintptr_t stream) {
  auto error = detail::error_record();
  detail::check(cugeo_raster_ddv_retrieve_cuda(tables.data(),source.data(),destination.data(),
      parameters.data(),counts.data(),statistics.data(),stream,&error),error,"DDV retrieval failed");
}

/** Calibrate corrected L1B DN with caller-supplied illumination and quality. */
inline void l1b_to_reflectance_cuda(const std::array<cugeo_raster_raster,3> &source,
    const cugeo_raster_raster &destination,const std::array<double,5> &parameters,
    std::uintptr_t stream) {
  auto error = detail::error_record();
  detail::check(cugeo_raster_l1b_to_reflectance_cuda(source.data(),&destination,
      parameters.data(),stream,&error),error,"L1B calibration failed");
}

/** Quality planes 1..8 clear; cloud plane 9 retained. All planes are UInt8. */
inline void quality_validity_cuda(const std::array<cugeo_raster_raster,9> &source,
    const cugeo_raster_raster &destination,std::uintptr_t stream) {
  auto error=detail::error_record();
  detail::check(cugeo_raster_quality_validity_cuda(source.data(),&destination,stream,&error),error,"Quality validity failed");
}

/** Elevation metres, solar zenith and local-grid azimuth to cosine/sky fields. */
inline void terrain_illumination_cuda(const std::array<cugeo_raster_raster,3> &source,
    const std::array<cugeo_raster_raster,2> &destination,const std::array<double,2> &spacing,
    bool horn,std::uintptr_t stream) {
  auto error=detail::error_record();
  detail::check(cugeo_raster_terrain_illumination_cuda(source.data(),destination.data(),spacing.data(),horn?1U:0U,stream,&error),error,"Terrain illumination failed");
}

/** Exact correction scratch bytes, without allocating or initializing CUDA. */
inline std::size_t surface_correction_workspace_bytes(std::size_t width,std::size_t height) {
  auto error=detail::error_record();std::size_t bytes=0;
  detail::check(cugeo_raster_surface_correction_workspace_bytes(width,height,&bytes,&error),error,"Correction workspace query failed");
  return bytes;
}

/** Apply the supplied correction ordering; C ABI defines arrays/units. */
inline void correct_surface_cuda(const std::array<cugeo_raster_raster,10> &source,
    const std::array<cugeo_raster_raster,2> &destination,const std::array<double,2> &parameters,
    std::uint32_t band,cugeo_raster_surface_correction mode,std::uintptr_t stream) {
  auto error=detail::error_record();
  detail::check(cugeo_raster_surface_correction_cuda(source.data(),destination.data(),parameters.data(),band,static_cast<std::uint32_t>(mode),stream,&error),error,"Surface correction failed");
}

/** Native SAFE solar and EGM96 terrain resources. */
class SurfaceGeometryPlan : public detail::infallible_owner<
                                cugeo_raster_surface_geometry_plan,
                                cugeo_raster_surface_geometry_plan_release> {
  using owner =
      detail::infallible_owner<cugeo_raster_surface_geometry_plan,
                               cugeo_raster_surface_geometry_plan_release>;
  static cugeo_raster_surface_geometry_plan *
  create(const cugeo_raster_sentinel2_product *product,
         const cugeo_raster_surface_geometry_options &options) {
    cugeo_raster_surface_geometry_plan *handle = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_surface_geometry_plan_create(product, &options,
                                                            &handle, &error),
                  error, "Surface geometry plan failed");
    return handle;
  }

public:
  SurfaceGeometryPlan(const cugeo_raster_sentinel2_product *product,
                      const cugeo_raster_surface_geometry_options &options)
      : owner(create(product, options)) {}
  cugeo_raster_surface_geometry_info info() const {
    cugeo_raster_surface_geometry_info info{};
    info.abi_size = sizeof(info);
    auto error = detail::error_record();
    detail::check(
        cugeo_raster_surface_geometry_plan_info(
            require_open("Surface geometry plan is closed"), &info, &error),
        error, "Surface geometry info failed");
    return info;
  }
  std::vector<std::string> resources() const {
    std::vector<std::string> paths;
    for (std::size_t i = 0; i < info().resource_count; ++i) {
      std::size_t bytes = 0;
      auto error = detail::error_record();
      detail::check(cugeo_raster_surface_geometry_resource_path(
                        native_handle(), i, nullptr, 0, &bytes, &error),
                    error, "Geometry resource query failed");
      std::vector<char> text(bytes);
      detail::check(
          cugeo_raster_surface_geometry_resource_path(
              native_handle(), i, text.data(), text.size(), &bytes, &error),
          error, "Geometry resource path failed");
      paths.emplace_back(text.data());
    }
    return paths;
  }
  static std::size_t workspace_bytes(std::size_t width, std::size_t height) {
    std::size_t bytes = 0;
    auto error = detail::error_record();
    detail::check(cugeo_raster_surface_geometry_workspace_bytes(width, height,
                                                                &bytes, &error),
                  error, "Geometry workspace query failed");
    return bytes;
  }
  static std::size_t illumination_workspace_bytes(std::size_t width,
                                                  std::size_t height) {
    std::size_t bytes = 0;
    auto error = detail::error_record();
    detail::check(cugeo_raster_surface_geometry_illumination_workspace_bytes(
                      width, height, &bytes, &error),
                  error, "Geometry workspace query failed");
    return bytes;
  }
};
/** Uploaded context-bound geometry. Calls wait only on the supplied stream. */
class SurfaceGeometryPrepared
    : public detail::infallible_owner<
          cugeo_raster_surface_geometry_prepared,
          cugeo_raster_surface_geometry_prepared_release> {
  using owner =
      detail::infallible_owner<cugeo_raster_surface_geometry_prepared,
                               cugeo_raster_surface_geometry_prepared_release>;
  static cugeo_raster_surface_geometry_prepared *
  create(const SurfaceGeometryPlan &plan, std::uintptr_t context,
         std::size_t maximum_rows, std::uintptr_t stream) {
    cugeo_raster_surface_geometry_prepared *handle = nullptr;
    auto error = detail::error_record();
    detail::check(cugeo_raster_surface_geometry_prepare_cuda(
                      plan.native_handle(), context, maximum_rows, stream,
                      &handle, &error),
                  error, "Geometry preparation failed");
    return handle;
  }

public:
  SurfaceGeometryPrepared(const SurfaceGeometryPlan &plan,
                          std::uintptr_t context, std::size_t maximum_rows,
                          std::uintptr_t stream)
      : owner(create(plan, context, maximum_rows, stream)) {}
  void execute(std::size_t x, std::size_t y,
               const std::array<cugeo_raster_raster, 6> &output,
               const cugeo_raster_raster &workspace, std::uint32_t band,
               std::uintptr_t stream) {
    auto error = detail::error_record();
    detail::check(cugeo_raster_surface_geometry_execute_cuda(
                      require_open("Geometry prepared object is closed"), x, y,
                      nullptr, nullptr, 0, output.data(), &workspace, band,
                      stream, &error),
                  error, "Geometry execution failed");
  }
  /** Write sampled viewing zenith and relative azimuth, in degrees. */
  void viewing(std::size_t x, std::size_t y,
               const std::array<cugeo_raster_raster, 2> &output,
               const cugeo_raster_raster &workspace, std::uint32_t band,
               std::uintptr_t stream) {
    auto error = detail::error_record();
    detail::check(cugeo_raster_surface_geometry_execute_cuda(
                      require_open("Geometry prepared object is closed"), x, y,
                      nullptr, nullptr, 3, output.data(), &workspace, band, stream,
                      &error), error, "Viewing geometry failed");
  }
  void relative_azimuth(std::size_t x, std::size_t y,
                        const cugeo_raster_raster &output,
                        const cugeo_raster_raster &workspace,
                        std::uint32_t band, std::uintptr_t stream) {
    auto error = detail::error_record();
    detail::check(cugeo_raster_surface_geometry_execute_cuda(
                      require_open("Geometry prepared object is closed"), x, y,
                      nullptr, nullptr, 1, &output, &workspace, band, stream,
                      &error),
                  error, "Relative azimuth failed");
  }
  void sample_solar(const std::array<cugeo_raster_surface_geometry_coordinate,
                                     2> &coordinates,
                    const std::array<cugeo_raster_raster, 6> &output,
                    const cugeo_raster_raster &workspace, std::uint32_t band,
                    std::uintptr_t stream) {
    auto error = detail::error_record();
    detail::check(cugeo_raster_surface_geometry_execute_cuda(
                      require_open("Geometry prepared object is closed"), 0, 0,
                      coordinates.data(), nullptr, 0, output.data(), &workspace,
                      band, stream, &error),
                  error, "Solar geometry failed");
  }
  void sample_registered_illumination(
      const std::array<cugeo_raster_surface_geometry_coordinate, 2>
          &coordinates,
      const std::array<double, 4> &registration, std::size_t x, std::size_t y,
      const cugeo_raster_raster &output, const cugeo_raster_raster &workspace,
      std::uintptr_t stream) {
    auto error = detail::error_record();
    detail::check(cugeo_raster_surface_geometry_sample_illumination_cuda(
                      require_open("Geometry prepared object is closed"), x, y,
                      coordinates.data(), registration.data(), &output,
                      &workspace, stream, &error),
                  error, "Registered illumination failed");
  }
  void sample_registered_solar(
      const std::array<cugeo_raster_surface_geometry_coordinate, 2>
          &coordinates,
      const std::array<double, 4> &registration, std::size_t x, std::size_t y,
      const std::array<cugeo_raster_raster, 6> &output,
      const cugeo_raster_raster &workspace, std::uint32_t band,
      std::uintptr_t stream) {
    auto error = detail::error_record();
    detail::check(cugeo_raster_surface_geometry_execute_cuda(
                      require_open("Geometry prepared object is closed"), x, y,
                      coordinates.data(), registration.data(), 0, output.data(),
                      &workspace, band, stream, &error),
                  error, "Registered solar geometry failed");
  }
};
/** Packed nodal Float64 scratch for acquisition-derived illumination. */
inline std::size_t source_illumination_workspace_bytes(std::size_t width,
                                                       std::size_t height) {
  auto error = detail::error_record();
  std::size_t bytes = 0;
  detail::check(cugeo_raster_source_illumination_workspace_bytes(
                    width, height, &bytes, &error),
                error, "Source illumination workspace failed");
  return bytes;
}
/** Registered physical-node illumination; units and ownership follow the C ABI.
 */
inline void source_illumination_cuda(
    const std::array<cugeo_raster_surface_geometry_coordinate, 6> &input,
    const cugeo_raster_raster &output, const cugeo_raster_raster &scratch,
    const std::array<double, 4> &registration, std::size_t x, std::size_t y,
    std::uintptr_t stream) {
  auto error = detail::error_record();
  detail::check(cugeo_raster_source_illumination_cuda(
                    input.data(), &output, &scratch, registration.data(), x, y,
                    stream, &error),
                error, "Source illumination failed");
}
/** Context-bound common-grid to raw-source coefficient sampler. */
class SurfaceFieldSampler : public detail::infallible_owner<
                                cugeo_raster_surface_field_sampler,
                                cugeo_raster_surface_field_sampler_release> {
  using owner =
      detail::infallible_owner<cugeo_raster_surface_field_sampler,
                               cugeo_raster_surface_field_sampler_release>;
  static cugeo_raster_surface_field_sampler *
  create(const std::array<double, 6> &transform, std::uint32_t epsg,
         std::size_t width, std::size_t height, std::size_t maximum_rows,
         std::uintptr_t context) {
    auto error = detail::error_record();
    cugeo_raster_surface_field_sampler *handle = nullptr;
    detail::check(cugeo_raster_surface_field_sampler_create(
                      transform.data(), epsg, width, height, maximum_rows,
                      context, &handle, &error),
                  error, "Source field sampler preparation failed");
    return handle;
  }

public:
  SurfaceFieldSampler(const std::array<double, 6> &transform,
                      std::uint32_t epsg, std::size_t width, std::size_t height,
                      std::size_t maximum_rows, std::uintptr_t context)
      : owner(create(transform, epsg, width, height, maximum_rows, context)) {}
  static std::size_t workspace_bytes(std::size_t width, std::size_t height) {
    auto error = detail::error_record();
    std::size_t bytes = 0;
    detail::check(cugeo_raster_surface_field_sampler_workspace_bytes(
                      width, height, &bytes, &error),
                  error, "Source field scratch query failed");
    return bytes;
  }
  void sample(const std::array<cugeo_raster_surface_geometry_coordinate, 2>
                  &coordinates,
              const std::array<double, 4> &registration, std::size_t x,
              std::size_t y, const std::array<cugeo_raster_raster, 3> &input,
              const std::array<cugeo_raster_raster, 3> &output,
              const cugeo_raster_raster &scratch, std::uintptr_t stream) {
    auto error = detail::error_record();
    detail::check(cugeo_raster_surface_field_sampler_sample_cuda(
                      require_open("Source sampler is closed"),
                      coordinates.data(), registration.data(), x, y,
                      input.data(), output.data(), &scratch, stream, &error),
                  error, "Source field sampling failed");
  }
};
/** Terrain-adjusted coefficient maps from provisional common-grid TOA. */
inline void
terrain_coefficients_cuda(const std::array<cugeo_raster_raster, 10> &inputs,
                          const std::array<cugeo_raster_raster, 4> &outputs,
                          const std::array<double, 2> &parameters,
                          std::uintptr_t stream) {
  auto error = detail::error_record();
  detail::check(
      cugeo_raster_terrain_coefficients_cuda(inputs.data(), outputs.data(),
                                             parameters.data(), stream, &error),
      error, "Terrain coefficient preparation failed");
}
class AtmosphericLut;
/** Owned immutable normalized coefficient LUT on the preparation CUDA context.
 */
class AtmosphericLutPrepared
    : public detail::infallible_owner<
          cugeo_raster_atmospheric_lut_prepared,
          cugeo_raster_atmospheric_lut_prepared_release> {
  using owner =
      detail::infallible_owner<cugeo_raster_atmospheric_lut_prepared,
                               cugeo_raster_atmospheric_lut_prepared_release>;
  friend class AtmosphericLut;
  explicit AtmosphericLutPrepared(cugeo_raster_atmospheric_lut_prepared *handle)
      : owner(handle) {}

public:
  static AtmosphericLutPrepared
  from_device(std::uint32_t band, const char *provenance,
              std::span<const char *const> names,
              std::span<const std::size_t> lengths,
              std::span<const double> nodes,
              const cugeo_raster_native_raster_v1 &values,
              std::uintptr_t context, std::uintptr_t stream) {
    if (names.size() != lengths.size())
      detail::raise(error_code::invalid_argument,
                    "LUT axis metadata lengths differ");
    auto error = detail::error_record();
    cugeo_raster_atmospheric_lut_prepared *handle = nullptr;
    detail::check(cugeo_raster_atmospheric_lut_prepare_device_cuda(
                      band, provenance, names.size(), names.data(),
                      lengths.data(), nodes.data(), nodes.size(), &values,
                      context, stream, &handle, &error),
                  error, "Device LUT preparation failed");
    return AtmosphericLutPrepared(handle);
  }
  std::size_t staging_bytes() const {
    auto error = detail::error_record();
    std::size_t bytes = 0;
    detail::check(cugeo_raster_atmospheric_lut_prepared_staging_bytes(
                      require_open("LUT is closed"), &bytes, &error),
                  error, "LUT staging query failed");
    return bytes;
  }
  void sample(std::span<const cugeo_raster_native_raster_v1> coordinates,
              const std::array<cugeo_raster_native_raster_v1, 3> &outputs,
              std::uintptr_t stream) const {
    auto error = detail::error_record();
    detail::check(cugeo_raster_atmospheric_lut_sample_cuda(
                      require_open("LUT is closed"), coordinates.data(),
                      coordinates.size(), outputs.data(), stream, &error),
                  error, "Atmospheric LUT sampling failed");
  }
};
/** Explicit host coefficient LUT; no atmospheric provider is selected
 * implicitly. */
class AtmosphericLut
    : public detail::infallible_owner<cugeo_raster_atmospheric_lut,
                                      cugeo_raster_atmospheric_lut_release> {
  using owner = detail::infallible_owner<cugeo_raster_atmospheric_lut,
                                         cugeo_raster_atmospheric_lut_release>;
  static cugeo_raster_atmospheric_lut *
  create(std::uint32_t band, const char *provenance,
         std::span<const char *const> names,
         std::span<const std::size_t> lengths, std::span<const double> nodes,
         const cugeo_raster_native_raster_v1 &values) {
    if (names.size() != lengths.size())
      detail::raise(error_code::invalid_argument,
                    "LUT axis metadata lengths differ");
    auto error = detail::error_record();
    cugeo_raster_atmospheric_lut *handle = nullptr;
    detail::check(cugeo_raster_atmospheric_lut_create(
                      band, provenance, names.size(), names.data(),
                      lengths.data(), nodes.data(), nodes.size(), &values,
                      &handle, &error),
                  error, "Atmospheric LUT creation failed");
    return handle;
  }

public:
  AtmosphericLut(std::uint32_t band, const char *provenance,
                 std::span<const char *const> names,
                 std::span<const std::size_t> lengths,
                 std::span<const double> nodes,
                 const cugeo_raster_native_raster_v1 &values)
      : owner(create(band, provenance, names, lengths, nodes, values)) {}
  AtmosphericLutPrepared prepare(std::uintptr_t context,
                                 std::uintptr_t stream) const {
    auto error = detail::error_record();
    cugeo_raster_atmospheric_lut_prepared *handle = nullptr;
    detail::check(cugeo_raster_atmospheric_lut_prepare_cuda(
                      require_open("LUT plan is closed"), context, stream,
                      &handle, &error),
                  error, "Atmospheric LUT preparation failed");
    return AtmosphericLutPrepared(handle);
  }
};
/** Float32/Float64 atmospheric input promotion into Float32 surface
 * reflectance. */
inline void
toa_to_surface_cuda(const std::array<cugeo_raster_native_raster_v1, 4> &inputs,
                    const cugeo_raster_raster &output, std::uintptr_t stream) {
  auto error = detail::error_record();
  detail::check(cugeo_raster_toa_to_surface_native_cuda(inputs.data(), &output,
                                                        stream, &error),
                error, "Native atmospheric inversion failed");
}

/** Enqueue ordered first-complete geometry/illumination or proven selection.
 * Caller retains all backing allocations and stream through completion/error
 * drain. Validation/launch errors throw here; observe execution errors when
 * completing the supplied stream. No completion wait or device allocation. */
inline void compose_surface_geometry(
    std::span<const cugeo_raster_raster> candidates,
    std::span<const cugeo_raster_raster> output,
    const cugeo_raster_native_raster_v1 *selection, std::int32_t index,
    std::uint32_t mode, std::uintptr_t stream) {
  if (candidates.size() != output.size() || candidates.size() > 7)
    throw std::invalid_argument("Geometry composition field count");
  auto error = detail::error_record();
  detail::check(cugeo_raster_surface_geometry_compose_cuda(
                    candidates.data(), output.data(),
                    static_cast<std::uint32_t>(candidates.size()), selection,
                    index, mode, stream, &error),
                error, "Geometry composition failed");
}
} // namespace cugeo::raster::extensions::sentinel2::surface_reflectance
