// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry/EllipsoidPatchTessellation.h"
#include "authoring/MeshAuthoring.h"

#include <usdex/core/AssetStructure.h>
#include <usdex/core/NameAlgo.h>
#include <usdex/core/StageAlgo.h>
#include <usdex/core/XformAlgo.h>

#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/tokens.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace
{

void require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

template <typename Function>
void requireRejected(Function&& function, const char* message)
{
    try
    {
        function();
    }
    catch (const std::exception&)
    {
        return;
    }
    throw std::runtime_error(message);
}

double distance(
    const std::array<double, 3>& left,
    const std::array<double, 3>& right
)
{
    return std::hypot(
        std::hypot(left[0] - right[0], left[1] - right[1]),
        left[2] - right[2]
    );
}

double unwrappedLongitude(double longitude, double west)
{
    return longitude < west ? longitude + 360.0 : longitude;
}

void checkSampledTriangleDeviation(
    const cugeo_proj_usd::detail::EllipsoidPatchTessellation& patch,
    double west
)
{
    std::vector<std::array<double, 3>> exact;
    exact.reserve(patch.longitudesDegrees.size());
    for (std::size_t index = 0; index < patch.longitudesDegrees.size(); ++index)
    {
        exact.push_back(cugeo_proj_usd::detail::wgs84EllipsoidSurfacePoint(
            patch.longitudesDegrees[index], patch.latitudesDegrees[index]
        ));
    }
    for (std::size_t face = 0; face < patch.topology.faceVertexCounts.size(); ++face)
    {
        require(
            patch.topology.faceVertexCounts[face] == 3,
            "ellipsoid patch emitted a non-triangle"
        );
        const std::size_t offset = face * 3;
        const int ia = patch.topology.faceVertexIndices[offset];
        const int ib = patch.topology.faceVertexIndices[offset + 1];
        const int ic = patch.topology.faceVertexIndices[offset + 2];
        constexpr int subdivisions = 4;
        for (int aWeight = 0; aWeight <= subdivisions; ++aWeight)
        {
            for (int bWeight = 0; bWeight <= subdivisions - aWeight; ++bWeight)
            {
                const int cWeight = subdivisions - aWeight - bWeight;
                const double wa = static_cast<double>(aWeight) / subdivisions;
                const double wb = static_cast<double>(bWeight) / subdivisions;
                const double wc = static_cast<double>(cWeight) / subdivisions;
                const double longitude =
                    wa * unwrappedLongitude(patch.longitudesDegrees[ia], west) +
                    wb * unwrappedLongitude(patch.longitudesDegrees[ib], west) +
                    wc * unwrappedLongitude(patch.longitudesDegrees[ic], west);
                const double latitude = wa * patch.latitudesDegrees[ia] +
                    wb * patch.latitudesDegrees[ib] +
                    wc * patch.latitudesDegrees[ic];
                const std::array<double, 3> surface =
                    cugeo_proj_usd::detail::wgs84EllipsoidSurfacePoint(
                        longitude, latitude
                    );
                const std::array<double, 3> chord{
                    wa * exact[ia][0] + wb * exact[ib][0] + wc * exact[ic][0],
                    wa * exact[ia][1] + wb * exact[ib][1] + wc * exact[ic][1],
                    wa * exact[ia][2] + wb * exact[ib][2] + wc * exact[ic][2],
                };
                require(
                    distance(surface, chord) <=
                        patch.conservativeChordErrorBoundMetres,
                    "sampled ellipsoid deviation exceeded the declared conservative bound"
                );
            }
        }
    }
}

void checkOutwardTriangles(
    const cugeo_proj_usd::detail::EllipsoidPatchTessellation& patch
)
{
    std::vector<pxr::GfVec3d> points;
    points.reserve(patch.longitudesDegrees.size());
    for (std::size_t index = 0; index < patch.longitudesDegrees.size(); ++index)
    {
        const auto point = cugeo_proj_usd::detail::wgs84EllipsoidSurfacePoint(
            patch.longitudesDegrees[index], patch.latitudesDegrees[index]
        );
        points.emplace_back(point[0], point[1], point[2]);
    }
    for (std::size_t face = 0; face < patch.topology.faceVertexCounts.size(); ++face)
    {
        const std::size_t offset = face * 3;
        const pxr::GfVec3d& a = points[patch.topology.faceVertexIndices[offset]];
        const pxr::GfVec3d& b = points[patch.topology.faceVertexIndices[offset + 1]];
        const pxr::GfVec3d& c = points[patch.topology.faceVertexIndices[offset + 2]];
        const pxr::GfVec3d normal = pxr::GfCross(b - a, c - a);
        require(normal.GetLength() > 0.0, "ellipsoid patch emitted a degenerate triangle");
        require(
            pxr::GfDot(normal, a + b + c) > 0.0,
            "ellipsoid patch triangle does not face away from the ellipsoid"
        );
    }
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2)
    {
        std::cerr << "usage: ellipsoid_patch_tessellation OUTPUT.usdc\n";
        return 2;
    }
    try
    {
        using cugeo_proj_usd::EllipsoidPatchRegion;
        using cugeo_proj_usd::detail::tessellateEllipsoidPatch;

        const EllipsoidPatchRegion antimeridian{
            179.5, 10.0, -179.5, 11.0, true
        };
        const auto coarse = tessellateEllipsoidPatch(
            antimeridian, 100.0, 17, 1'000'000
        );
        const auto fine = tessellateEllipsoidPatch(
            antimeridian, 1.0, 17, 1'000'000
        );
        require(
            coarse.conservativeChordErrorBoundMetres <= 100.0 &&
                fine.conservativeChordErrorBoundMetres <= 1.0,
            "adaptive tessellation exceeded its requested chord error"
        );
        require(
            fine.longitudesDegrees.size() > coarse.longitudesDegrees.size(),
            "tighter chord tolerance did not refine the patch"
        );
        require(
            std::all_of(
                fine.longitudesDegrees.begin(),
                fine.longitudesDegrees.end(),
                [](double value) { return value >= -180.0 && value < 180.0; }
            ),
            "antimeridian patch emitted noncanonical longitude inputs"
        );
        checkSampledTriangleDeviation(fine, antimeridian.westLongitudeDegrees);
        checkOutwardTriangles(fine);

        const auto southPole = tessellateEllipsoidPatch(
            EllipsoidPatchRegion{ 20.0, -90.0, 21.0, -89.0, false },
            10.0,
            17,
            1'000'000
        );
        const auto northPole = tessellateEllipsoidPatch(
            EllipsoidPatchRegion{ 20.0, 89.0, 21.0, 90.0, false },
            10.0,
            17,
            1'000'000
        );
        require(
            std::count(southPole.latitudesDegrees.begin(), southPole.latitudesDegrees.end(), -90.0) == 1 &&
                std::count(northPole.latitudesDegrees.begin(), northPole.latitudesDegrees.end(), 90.0) == 1,
            "polar patch did not collapse its pole to one vertex"
        );
        checkOutwardTriangles(southPole);
        checkOutwardTriangles(northPole);

        const auto left = tessellateEllipsoidPatch(
            EllipsoidPatchRegion{ 10.0, 40.0, 11.0, 41.0, false },
            10.0,
            99,
            1'000'000
        );
        const auto right = tessellateEllipsoidPatch(
            EllipsoidPatchRegion{ 11.0, 40.0, 12.0, 41.0, false },
            10.0,
            99,
            1'000'000
        );
        struct SeamVertex
        {
            std::int64_t id = 0;
            std::array<double, 3> world{};
        };
        std::unordered_map<double, SeamVertex> leftEdge;
        for (std::size_t index = 0; index < left.longitudesDegrees.size(); ++index)
        {
            if (left.longitudesDegrees[index] == 11.0)
            {
                leftEdge.emplace(
                    left.latitudesDegrees[index],
                    SeamVertex{
                        left.stableVertexIds[index],
                        cugeo_proj_usd::detail::wgs84EllipsoidSurfacePoint(
                            left.longitudesDegrees[index],
                            left.latitudesDegrees[index]
                        ),
                    }
                );
            }
        }
        const std::array<double, 3> commonOrigin{ 1.0, 2.0, 3.0 };
        std::size_t shared = 0;
        for (std::size_t index = 0; index < right.longitudesDegrees.size(); ++index)
        {
            if (right.longitudesDegrees[index] == 11.0)
            {
                const auto found = leftEdge.find(right.latitudesDegrees[index]);
                const auto rightWorld =
                    cugeo_proj_usd::detail::wgs84EllipsoidSurfacePoint(
                        right.longitudesDegrees[index],
                        right.latitudesDegrees[index]
                    );
                require(
                    found != leftEdge.end() &&
                        found->second.id == right.stableVertexIds[index] &&
                        found->second.world == rightWorld,
                    "adjacent patch seam coordinate did not preserve its stable ID"
                );
                const pxr::GfVec3f leftLocal(
                    static_cast<float>(found->second.world[0] - commonOrigin[0]),
                    static_cast<float>(found->second.world[1] - commonOrigin[1]),
                    static_cast<float>(found->second.world[2] - commonOrigin[2])
                );
                const pxr::GfVec3f rightLocal(
                    static_cast<float>(rightWorld[0] - commonOrigin[0]),
                    static_cast<float>(rightWorld[1] - commonOrigin[1]),
                    static_cast<float>(rightWorld[2] - commonOrigin[2])
                );
                require(
                    leftLocal == rightLocal,
                    "adjacent patches did not reconstruct a bit-identical local seam"
                );
                ++shared;
            }
        }
        require(shared > 1, "adjacent patches did not share a sampled edge");

        const auto differentNamespace = tessellateEllipsoidPatch(
            EllipsoidPatchRegion{ 10.0, 40.0, 11.0, 41.0, false },
            10.0,
            100,
            1'000'000
        );
        require(
            differentNamespace.stableVertexIds != left.stableVertexIds,
            "stable-ID namespace did not separate otherwise identical patches"
        );

        requireRejected(
            [&] {
                tessellateEllipsoidPatch(
                    EllipsoidPatchRegion{ 10.0, 0.0, -10.0, 1.0, false },
                    1.0,
                    0,
                    1'000'000
                );
            },
            "longitude order mismatch was accepted"
        );
        requireRejected(
            [&] {
                tessellateEllipsoidPatch(
                    antimeridian, 1.0e-12, 0, 100
                );
            },
            "impossible tessellation capacity was accepted"
        );
        requireRejected(
            [&] {
                tessellateEllipsoidPatch(
                    EllipsoidPatchRegion{ -180.0, -1.0, 180.0, 1.0, false },
                    1.0,
                    0,
                    1'000'000
                );
            },
            "ambiguous full-longitude patch was accepted"
        );

        const std::filesystem::path output = std::filesystem::absolute(argv[1]);
        std::error_code ignored;
        std::filesystem::remove(output, ignored);
        const EllipsoidPatchRegion authoredRegion{
            179.99, 10.0, -179.99, 10.02, true
        };
        const auto authored = tessellateEllipsoidPatch(
            authoredRegion, 1.0, 1234, 100'000
        );
        std::vector<std::array<double, 3>> exactPoints;
        exactPoints.reserve(authored.longitudesDegrees.size());
        std::array<double, 3> minimum{
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(),
            std::numeric_limits<double>::infinity(),
        };
        std::array<double, 3> maximum{
            -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
        };
        for (std::size_t index = 0; index < authored.longitudesDegrees.size(); ++index)
        {
            const auto point = cugeo_proj_usd::detail::wgs84EllipsoidSurfacePoint(
                authored.longitudesDegrees[index], authored.latitudesDegrees[index]
            );
            exactPoints.push_back(point);
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                minimum[axis] = std::min(minimum[axis], point[axis]);
                maximum[axis] = std::max(maximum[axis], point[axis]);
            }
        }
        const std::array<double, 3> origin{
            (minimum[0] + maximum[0]) * 0.5,
            (minimum[1] + maximum[1]) * 0.5,
            (minimum[2] + maximum[2]) * 0.5,
        };
        pxr::VtVec3fArray localPoints;
        localPoints.reserve(exactPoints.size());
        for (const auto& point : exactPoints)
        {
            localPoints.emplace_back(
                static_cast<float>(point[0] - origin[0]),
                static_cast<float>(point[1] - origin[1]),
                static_cast<float>(point[2] - origin[2])
            );
        }
        const pxr::VtInt64Array stableIds(
            authored.stableVertexIds.begin(), authored.stableVertexIds.end()
        );
        const auto topology = cugeo_proj_usd::detail::prepareMeshTopology(
            authored.topology, localPoints.size()
        );

        pxr::TfErrorMark errors;
        pxr::UsdStageRefPtr stage = usdex::core::createStage(
            output.string(),
            "World",
            pxr::UsdGeomTokens->z,
            pxr::UsdGeomLinearUnits::meters,
            "cugeo-proj-usd ellipsoid patch CPU fixture"
        );
        require(static_cast<bool>(stage), "could not create ellipsoid patch stage");
        const pxr::UsdGeomXform root = usdex::core::defineXform(
            stage, pxr::SdfPath("/World")
        );
        pxr::GfTransform transform;
        transform.SetTranslation(pxr::GfVec3d(origin[0], origin[1], origin[2]));
        require(
            usdex::core::setLocalTransform(root, transform),
            "could not set ellipsoid patch ECEF origin"
        );
        usdex::core::NameCache names;
        const auto geometry = cugeo_proj_usd::detail::authorMeshGeometry(
            root.GetPrim(),
            "EllipsoidPatch",
            topology,
            localPoints,
            stableIds,
            names
        );
        require(geometry.materialPaths.empty(), "coordinate-only patch authored materials");
        require(
            !pxr::UsdGeomPrimvarsAPI(geometry.mesh).GetPrimvar(pxr::TfToken("st")).IsDefined(),
            "coordinate-only patch authored raster UVs"
        );
        require(
            usdex::core::configureComponentHierarchy(root.GetPrim()),
            "could not configure ellipsoid patch component hierarchy"
        );
        pxr::VtDictionary metadata;
        cugeo_proj_usd::detail::EllipsoidPatchMetadata patchMetadata;
        patchMetadata.region = authoredRegion;
        patchMetadata.stableIdNamespace = 1234;
        patchMetadata.longitudeSegmentCount = authored.longitudeSegmentCount;
        patchMetadata.latitudeSegmentCount = authored.latitudeSegmentCount;
        patchMetadata.longitudeSpanDegrees = authored.longitudeSpanDegrees;
        patchMetadata.requestedChordErrorMetres = 1.0;
        patchMetadata.conservativeChordErrorBoundMetres =
            authored.conservativeChordErrorBoundMetres;
        cugeo_proj_usd::detail::addEllipsoidPatchMetadata(metadata, patchMetadata);
        root.GetPrim().SetCustomDataByKey(
            pxr::TfToken("cugeo_proj"), pxr::VtValue(metadata)
        );
        usdex::core::saveStage(
            stage,
            "cugeo-proj-usd ellipsoid patch CPU fixture",
            "coordinate-only adaptive WGS 84 ellipsoid patch"
        );
        stage.Reset();
        require(errors.IsClean(), "OpenUSD reported an ellipsoid authoring error");

        stage = pxr::UsdStage::Open(output.string());
        require(static_cast<bool>(stage), "could not reopen ellipsoid patch fixture");
        cugeo_proj_usd::detail::verifyMeshGeometry(
            stage,
            pxr::SdfPath("/World/EllipsoidPatch"),
            topology,
            localPoints,
            stableIds,
            geometry
        );
        cugeo_proj_usd::detail::verifyEllipsoidPatchMetadata(
            stage->GetPrimAtPath(pxr::SdfPath("/World")), patchMetadata
        );
        stage.Reset();
        require(errors.IsClean(), "OpenUSD reported an ellipsoid reopen error");
        std::cout << "ellipsoid patch tessellation passed: "
                  << authored.longitudesDegrees.size() << " vertices, "
                  << authored.topology.faceVertexCounts.size() << " triangles\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
