// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo_proj_usd/geocentric_local_frame.h>
#include <cugeo_proj_usd/point_tile_exporter.h>

#include <cugeo/proj/geocentric.h>
#include <cugeo/proj/proj.h>

#include <string>

namespace cugeo_proj_usd::detail
{

// The cugeo-proj explain records of one export and the representation facts
// the exporter derives from them. Unit factors are finite and positive.
struct OperationEvidence
{
    std::string plan;
    std::string prepared;
    std::string axisMapping;
    std::string heightPolicy;
    double xUnitToMetre = 0.0;
    double yUnitToMetre = 0.0;
};

// Reads the logical-plan and prepared-transform explain records. Requires
// matching semantic fingerprints and a two-dimensional always_xy plan with
// linear projected output; throws std::invalid_argument for a plan the point
// export does not support and std::runtime_error for an unreadable record.
OperationEvidence inspectOperation(
    const cugeo_proj_plan* plan,
    const cugeo_proj_prepared* prepared
);

// Reads the geocentric explain records. Requires the exact forward EPSG:4978
// profile that heightPolicy selects; throws std::invalid_argument otherwise.
// Unit factors are 1.
OperationEvidence inspectGeocentricOperation(
    const cugeo_proj_geocentric_plan_v1& plan,
    const cugeo_proj_geocentric_prepared_v1* prepared,
    HeightPolicy heightPolicy
);

// Metadata names of the export policies; throw std::invalid_argument for an
// unknown enumerator.
std::string heightPolicyName(HeightPolicy policy);
std::string originPolicyName(OriginPolicy policy);
std::string geocentricLocalFramePolicyName(GeocentricLocalFramePolicy policy);

} // namespace cugeo_proj_usd::detail
