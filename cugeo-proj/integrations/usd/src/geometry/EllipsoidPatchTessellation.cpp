// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry/EllipsoidPatchTessellation.h"

#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace cugeo_proj_usd::detail
{
namespace
{

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kDegreesToRadians = kPi / 180.0;
constexpr double kWgs84EccentricitySquared = 0.0066943799901413165;
constexpr double kChordHessianFactor = 8.0;

bool finiteRegion(const EllipsoidPatchRegion& region)
{
    return std::isfinite(region.westLongitudeDegrees) &&
        std::isfinite(region.eastLongitudeDegrees) &&
        std::isfinite(region.southLatitudeDegrees) &&
        std::isfinite(region.northLatitudeDegrees);
}

double canonicalLongitude(double longitude) noexcept
{
    if (longitude >= -180.0 && longitude < 180.0)
    {
        return longitude == 0.0 ? 0.0 : longitude;
    }
    double value = std::fmod(longitude + 180.0, 360.0);
    if (value < 0.0)
    {
        value += 360.0;
    }
    value -= 180.0;
    return value == 0.0 ? 0.0 : value;
}

std::uint64_t doubleBits(double value) noexcept
{
    std::uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

std::uint64_t mix(std::uint64_t value) noexcept
{
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

std::int64_t stableId(
    double longitudeDegrees,
    double latitudeDegrees,
    std::uint64_t stableIdNamespace
) noexcept
{
    // Longitude has no geometric meaning at either pole. Canonicalizing it to
    // zero gives independently tessellated polar patches the same seam ID.
    const double longitude = std::abs(latitudeDegrees) == 90.0
        ? 0.0
        : canonicalLongitude(longitudeDegrees);
    const std::uint64_t bits = mix(
        mix(doubleBits(longitude) ^ stableIdNamespace) ^
        mix(doubleBits(latitudeDegrees))
    );
    std::int64_t result = 0;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

std::size_t checkedSegments(double spanRadians, double maximumStepRadians)
{
    const double required = std::ceil(spanRadians / maximumStepRadians);
    if (!std::isfinite(required) || required < 1.0 ||
        required > static_cast<double>(std::numeric_limits<std::size_t>::max()))
    {
        throw std::invalid_argument(
            "ellipsoid patch chord tolerance requires an unrepresentable segment count"
        );
    }
    return static_cast<std::size_t>(required);
}

std::size_t checkedAdd(std::size_t left, std::size_t right)
{
    if (right > std::numeric_limits<std::size_t>::max() - left)
    {
        throw std::invalid_argument("ellipsoid patch vertex count overflow");
    }
    return left + right;
}

std::size_t checkedMultiply(std::size_t left, std::size_t right)
{
    if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left)
    {
        throw std::invalid_argument("ellipsoid patch vertex count overflow");
    }
    return left * right;
}

void appendTriangle(HostMeshTopology& topology, int first, int second, int third)
{
    topology.faceVertexCounts.push_back(3);
    topology.faceVertexIndices.push_back(first);
    topology.faceVertexIndices.push_back(second);
    topology.faceVertexIndices.push_back(third);
}

std::int64_t dictionaryInteger(
    const pxr::VtDictionary& metadata,
    const char* key
)
{
    const auto found = metadata.find(key);
    if (found == metadata.end() || !found->second.IsHolding<std::int64_t>())
    {
        throw std::runtime_error(std::string("missing ellipsoid patch metadata key: ") + key);
    }
    return found->second.UncheckedGet<std::int64_t>();
}

double dictionaryDouble(const pxr::VtDictionary& metadata, const char* key)
{
    const auto found = metadata.find(key);
    if (found == metadata.end() || !found->second.IsHolding<double>())
    {
        throw std::runtime_error(std::string("missing ellipsoid patch metadata key: ") + key);
    }
    return found->second.UncheckedGet<double>();
}

bool dictionaryBool(const pxr::VtDictionary& metadata, const char* key)
{
    const auto found = metadata.find(key);
    if (found == metadata.end() || !found->second.IsHolding<bool>())
    {
        throw std::runtime_error(std::string("missing ellipsoid patch metadata key: ") + key);
    }
    return found->second.UncheckedGet<bool>();
}

std::string dictionaryString(const pxr::VtDictionary& metadata, const char* key)
{
    const auto found = metadata.find(key);
    if (found == metadata.end() || !found->second.IsHolding<std::string>())
    {
        throw std::runtime_error(std::string("missing ellipsoid patch metadata key: ") + key);
    }
    return found->second.UncheckedGet<std::string>();
}

} // namespace

EllipsoidPatchTessellation tessellateEllipsoidPatch(
    const EllipsoidPatchRegion& region,
    double maximumChordErrorMetres,
    std::uint64_t stableIdNamespace,
    std::size_t maximumVertices
)
{
    if (!finiteRegion(region) || region.westLongitudeDegrees < -180.0 ||
        region.westLongitudeDegrees > 180.0 ||
        region.eastLongitudeDegrees < -180.0 ||
        region.eastLongitudeDegrees > 180.0 ||
        region.southLatitudeDegrees < -90.0 ||
        region.northLatitudeDegrees > 90.0 ||
        !(region.southLatitudeDegrees < region.northLatitudeDegrees))
    {
        throw std::invalid_argument(
            "ellipsoid patch requires finite WGS 84 longitude/latitude bounds"
        );
    }
    if ((!region.crossesAntimeridian &&
         !(region.westLongitudeDegrees < region.eastLongitudeDegrees)) ||
        (region.crossesAntimeridian &&
         !(region.eastLongitudeDegrees < region.westLongitudeDegrees)))
    {
        throw std::invalid_argument(
            "ellipsoid patch antimeridian policy does not match its longitude order"
        );
    }
    const double unwrappedEast = region.crossesAntimeridian
        ? region.eastLongitudeDegrees + 360.0
        : region.eastLongitudeDegrees;
    const double longitudeSpanDegrees =
        unwrappedEast - region.westLongitudeDegrees;
    if (!(longitudeSpanDegrees > 0.0) || !(longitudeSpanDegrees < 360.0))
    {
        throw std::invalid_argument(
            "ellipsoid patch longitude span must be greater than zero and less than 360 degrees"
        );
    }
    if (!std::isfinite(maximumChordErrorMetres) ||
        !(maximumChordErrorMetres > 0.0) || maximumVertices < 3)
    {
        throw std::invalid_argument(
            "ellipsoid patch chord tolerance and vertex capacity must be positive"
        );
    }

    // Assign half the error budget independently to each parameter direction.
    // Combined with the 8*a global triangle interpolation bound, this makes
    // the declared result no larger than the caller's requested tolerance.
    const double maximumStepRadians = std::sqrt(
        maximumChordErrorMetres /
        (2.0 * kChordHessianFactor * kWgs84SemiMajorMetres)
    );
    std::size_t longitudeSegments = checkedSegments(
        longitudeSpanDegrees * kDegreesToRadians, maximumStepRadians
    );
    std::size_t latitudeSegments = checkedSegments(
        (region.northLatitudeDegrees - region.southLatitudeDegrees) *
            kDegreesToRadians,
        maximumStepRadians
    );
    if (region.southLatitudeDegrees == -90.0 &&
        region.northLatitudeDegrees == 90.0 && latitudeSegments < 2)
    {
        latitudeSegments = 2;
    }

    const bool southPole = region.southLatitudeDegrees == -90.0;
    const bool northPole = region.northLatitudeDegrees == 90.0;
    const std::size_t rowCount = checkedAdd(latitudeSegments, 1);
    const std::size_t regularRowCount =
        rowCount - static_cast<std::size_t>(southPole) -
        static_cast<std::size_t>(northPole);
    const std::size_t regularColumns = checkedAdd(longitudeSegments, 1);
    std::size_t vertexCount = checkedMultiply(regularRowCount, regularColumns);
    vertexCount = checkedAdd(vertexCount, static_cast<std::size_t>(southPole));
    vertexCount = checkedAdd(vertexCount, static_cast<std::size_t>(northPole));
    if (vertexCount > maximumVertices || vertexCount > static_cast<std::size_t>(INT_MAX))
    {
        throw std::invalid_argument(
            "ellipsoid patch chord tolerance exceeds exporter vertex capacity"
        );
    }

    EllipsoidPatchTessellation result;
    result.longitudeSegmentCount = longitudeSegments;
    result.latitudeSegmentCount = latitudeSegments;
    result.longitudeSpanDegrees = longitudeSpanDegrees;
    result.longitudesDegrees.reserve(vertexCount);
    result.latitudesDegrees.reserve(vertexCount);
    result.stableVertexIds.reserve(vertexCount);
    result.topology.sourceOrientation = MeshSourceOrientation::rightHanded;
    result.topology.normalInterpolation = MeshNormalInterpolation::vertex;
    result.topology.uvInterpolation = MeshUvInterpolation::none;

    struct Row
    {
        int first = 0;
        bool pole = false;
    };
    std::vector<Row> rows;
    rows.reserve(rowCount);
    std::unordered_set<std::int64_t> uniqueIds;
    uniqueIds.reserve(vertexCount);
    for (std::size_t row = 0; row < rowCount; ++row)
    {
        const double latitude = row == latitudeSegments
            ? region.northLatitudeDegrees
            : region.southLatitudeDegrees +
                (region.northLatitudeDegrees - region.southLatitudeDegrees) *
                    static_cast<double>(row) /
                    static_cast<double>(latitudeSegments);
        const bool pole = std::abs(latitude) == 90.0;
        rows.push_back(Row{ static_cast<int>(result.longitudesDegrees.size()), pole });
        const std::size_t columns = pole ? 1 : regularColumns;
        for (std::size_t column = 0; column < columns; ++column)
        {
            const double unwrappedLongitude = pole
                ? 0.0
                : (column == longitudeSegments
                       ? unwrappedEast
                       : region.westLongitudeDegrees + longitudeSpanDegrees *
                             static_cast<double>(column) /
                             static_cast<double>(longitudeSegments));
            const double longitude = canonicalLongitude(unwrappedLongitude);
            const std::int64_t id = stableId(
                longitude, latitude, stableIdNamespace
            );
            if (!uniqueIds.insert(id).second)
            {
                throw std::runtime_error(
                    "coordinate-derived ellipsoid patch stable vertex ID collision"
                );
            }
            result.longitudesDegrees.push_back(longitude);
            result.latitudesDegrees.push_back(latitude);
            result.stableVertexIds.push_back(id);
        }
    }

    const std::size_t maximumFaceCount = checkedMultiply(
        checkedMultiply(latitudeSegments, longitudeSegments), 2
    );
    result.topology.faceVertexCounts.reserve(maximumFaceCount);
    result.topology.faceVertexIndices.reserve(
        checkedMultiply(maximumFaceCount, 3)
    );
    for (std::size_t row = 0; row < latitudeSegments; ++row)
    {
        const Row lower = rows[row];
        const Row upper = rows[row + 1];
        for (std::size_t column = 0; column < longitudeSegments; ++column)
        {
            if (lower.pole)
            {
                appendTriangle(
                    result.topology,
                    lower.first,
                    upper.first + static_cast<int>(column + 1),
                    upper.first + static_cast<int>(column)
                );
            }
            else if (upper.pole)
            {
                appendTriangle(
                    result.topology,
                    lower.first + static_cast<int>(column),
                    lower.first + static_cast<int>(column + 1),
                    upper.first
                );
            }
            else
            {
                const int lowerLeft = lower.first + static_cast<int>(column);
                const int lowerRight = lowerLeft + 1;
                const int upperLeft = upper.first + static_cast<int>(column);
                const int upperRight = upperLeft + 1;
                appendTriangle(
                    result.topology, lowerLeft, lowerRight, upperRight
                );
                appendTriangle(
                    result.topology, lowerLeft, upperRight, upperLeft
                );
            }
        }
    }

    const double longitudeStepRadians =
        longitudeSpanDegrees * kDegreesToRadians /
        static_cast<double>(longitudeSegments);
    const double latitudeStepRadians =
        (region.northLatitudeDegrees - region.southLatitudeDegrees) *
        kDegreesToRadians / static_cast<double>(latitudeSegments);
    result.conservativeChordErrorBoundMetres =
        kChordHessianFactor * kWgs84SemiMajorMetres *
        (longitudeStepRadians * longitudeStepRadians +
         latitudeStepRadians * latitudeStepRadians);
    if (result.conservativeChordErrorBoundMetres > maximumChordErrorMetres *
            (1.0 + 16.0 * std::numeric_limits<double>::epsilon()))
    {
        throw std::logic_error("ellipsoid patch tessellation did not meet its chord bound");
    }
    return result;
}

std::array<double, 3> wgs84EllipsoidSurfacePoint(
    double longitudeDegrees,
    double latitudeDegrees
) noexcept
{
    const double longitude = longitudeDegrees * kDegreesToRadians;
    const double latitude = latitudeDegrees * kDegreesToRadians;
    const double sinLatitude = std::sin(latitude);
    const double cosLatitude = std::cos(latitude);
    const double radius = kWgs84SemiMajorMetres /
        std::sqrt(1.0 - kWgs84EccentricitySquared * sinLatitude * sinLatitude);
    return {
        radius * cosLatitude * std::cos(longitude),
        radius * cosLatitude * std::sin(longitude),
        radius * (1.0 - kWgs84EccentricitySquared) * sinLatitude,
    };
}

void addEllipsoidPatchMetadata(
    pxr::VtDictionary& metadata,
    const EllipsoidPatchMetadata& patch
)
{
    metadata["schema"] = pxr::VtValue(
        std::string("cugeo.proj.usd.ellipsoid-patch-metadata.v1")
    );
    metadata["geometryMode"] = pxr::VtValue(std::string("ellipsoid-patch"));
    metadata["surfaceModel"] = pxr::VtValue(
        std::string("wgs84-ellipsoid-height-zero")
    );
    metadata["coordinateInput"] = pxr::VtValue(
        std::string("epsg-4326-always-xy-longitude-latitude")
    );
    metadata["tessellationPolicy"] = pxr::VtValue(
        std::string("adaptive-coordinate-only-angular-grid")
    );
    metadata["chordErrorBoundMethod"] = pxr::VtValue(
        std::string(kEllipsoidPatchChordBoundMethod)
    );
    metadata["westLongitudeDegrees"] = pxr::VtValue(
        patch.region.westLongitudeDegrees
    );
    metadata["southLatitudeDegrees"] = pxr::VtValue(
        patch.region.southLatitudeDegrees
    );
    metadata["eastLongitudeDegrees"] = pxr::VtValue(
        patch.region.eastLongitudeDegrees
    );
    metadata["northLatitudeDegrees"] = pxr::VtValue(
        patch.region.northLatitudeDegrees
    );
    metadata["crossesAntimeridian"] = pxr::VtValue(
        patch.region.crossesAntimeridian
    );
    metadata["longitudeSpanDegrees"] = pxr::VtValue(
        patch.longitudeSpanDegrees
    );
    metadata["longitudeSegmentCount"] = pxr::VtValue(
        static_cast<std::int64_t>(patch.longitudeSegmentCount)
    );
    metadata["latitudeSegmentCount"] = pxr::VtValue(
        static_cast<std::int64_t>(patch.latitudeSegmentCount)
    );
    metadata["stableIdNamespace"] = pxr::VtValue(
        std::to_string(patch.stableIdNamespace)
    );
    metadata["requestedChordErrorMetres"] = pxr::VtValue(
        patch.requestedChordErrorMetres
    );
    metadata["conservativeChordErrorBoundMetres"] = pxr::VtValue(
        patch.conservativeChordErrorBoundMetres
    );
    metadata["coordinateOperationErrorBudgetMetres"] = pxr::VtValue(
        patch.coordinateOperationErrorBudgetMetres
    );
    metadata["conservativeFloatReconstructionBoundMetres"] = pxr::VtValue(
        patch.conservativeFloatReconstructionBoundMetres
    );
    metadata["rasterUvPolicy"] = pxr::VtValue(std::string("absent-cugeo-raster-owned"));
    metadata["textureGeolocationPolicy"] = pxr::VtValue(
        std::string("absent-cugeo-raster-owned")
    );
}

void verifyEllipsoidPatchMetadata(
    const pxr::UsdPrim& root,
    const EllipsoidPatchMetadata& patch
)
{
    const pxr::VtValue value = root
        ? root.GetCustomDataByKey(pxr::TfToken("cugeo_proj"))
        : pxr::VtValue{};
    if (!root || !value.IsHolding<pxr::VtDictionary>())
    {
        throw std::runtime_error("reopened ellipsoid patch has no cugeo_proj metadata");
    }
    const pxr::VtDictionary& metadata = value.UncheckedGet<pxr::VtDictionary>();
    if (dictionaryString(metadata, "schema") !=
            "cugeo.proj.usd.ellipsoid-patch-metadata.v1" ||
        dictionaryString(metadata, "geometryMode") != "ellipsoid-patch" ||
        dictionaryString(metadata, "surfaceModel") !=
            "wgs84-ellipsoid-height-zero" ||
        dictionaryString(metadata, "coordinateInput") !=
            "epsg-4326-always-xy-longitude-latitude" ||
        dictionaryString(metadata, "tessellationPolicy") !=
            "adaptive-coordinate-only-angular-grid" ||
        dictionaryString(metadata, "chordErrorBoundMethod") !=
            kEllipsoidPatchChordBoundMethod ||
        dictionaryDouble(metadata, "westLongitudeDegrees") !=
            patch.region.westLongitudeDegrees ||
        dictionaryDouble(metadata, "southLatitudeDegrees") !=
            patch.region.southLatitudeDegrees ||
        dictionaryDouble(metadata, "eastLongitudeDegrees") !=
            patch.region.eastLongitudeDegrees ||
        dictionaryDouble(metadata, "northLatitudeDegrees") !=
            patch.region.northLatitudeDegrees ||
        dictionaryBool(metadata, "crossesAntimeridian") !=
            patch.region.crossesAntimeridian ||
        dictionaryDouble(metadata, "longitudeSpanDegrees") !=
            patch.longitudeSpanDegrees ||
        dictionaryInteger(metadata, "longitudeSegmentCount") !=
            static_cast<std::int64_t>(patch.longitudeSegmentCount) ||
        dictionaryInteger(metadata, "latitudeSegmentCount") !=
            static_cast<std::int64_t>(patch.latitudeSegmentCount) ||
        dictionaryString(metadata, "stableIdNamespace") !=
            std::to_string(patch.stableIdNamespace) ||
        dictionaryDouble(metadata, "requestedChordErrorMetres") !=
            patch.requestedChordErrorMetres ||
        dictionaryDouble(metadata, "conservativeChordErrorBoundMetres") !=
            patch.conservativeChordErrorBoundMetres ||
        dictionaryDouble(metadata, "coordinateOperationErrorBudgetMetres") !=
            patch.coordinateOperationErrorBudgetMetres ||
        dictionaryDouble(metadata, "conservativeFloatReconstructionBoundMetres") !=
            patch.conservativeFloatReconstructionBoundMetres ||
        dictionaryString(metadata, "rasterUvPolicy") != "absent-cugeo-raster-owned" ||
        dictionaryString(metadata, "textureGeolocationPolicy") !=
            "absent-cugeo-raster-owned")
    {
        throw std::runtime_error("reopened ellipsoid patch metadata changed");
    }
}

} // namespace cugeo_proj_usd::detail
