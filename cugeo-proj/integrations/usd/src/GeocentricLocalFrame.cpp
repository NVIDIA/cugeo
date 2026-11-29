// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/geocentric_local_frame.h>
#include <cugeo/proj/local_frame.hpp>

#include <algorithm>
#include <iterator>

namespace cugeo_proj_usd
{

Wgs84EnuFrame makeWgs84EnuFrame(const Wgs84EnuAnchor& anchor)
{
    const auto prepared = cugeo::proj::wgs84_enu_frame::prepare({
        anchor.longitudeDegrees,
        anchor.latitudeDegrees,
        anchor.ellipsoidalHeightMetres,
    });
    const auto& native = prepared.native();
    Wgs84EnuFrame frame;
    frame.anchor = anchor;
    std::copy(std::begin(native.ecef_origin_metres),
              std::end(native.ecef_origin_metres), frame.ecefOriginMetres.begin());
    std::copy(std::begin(native.local_axis_ecef_rows),
              std::end(native.local_axis_ecef_rows), frame.localAxisEcefRows.begin());
    return frame;
}

} // namespace cugeo_proj_usd
