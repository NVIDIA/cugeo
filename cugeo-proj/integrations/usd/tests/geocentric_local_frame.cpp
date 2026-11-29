// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo_proj_usd/geocentric_local_frame.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{

[[noreturn]] void fail(const char* message)
{
    std::cerr << message << '\n';
    std::exit(1);
}

void requireNear(double actual, double expected, double tolerance, const char* message)
{
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance)
    {
        fail(message);
    }
}

double dotRow(const std::array<double, 9>& rows, int left, int right)
{
    double result = 0.0;
    for (int axis = 0; axis < 3; ++axis)
    {
        result += rows[left * 3 + axis] * rows[right * 3 + axis];
    }
    return result;
}

} // namespace

int main()
{
    try
    {
        constexpr double semiMajor = 6378137.0;
        constexpr double semiMinor = 6356752.314245179;
        const cugeo_proj_usd::Wgs84EnuFrame equator =
            cugeo_proj_usd::makeWgs84EnuFrame({ 0.0, 0.0, 0.0 });
        if (equator.ecefOriginMetres != std::array<double, 3>{ semiMajor, 0.0, 0.0 } ||
            equator.localAxisEcefRows !=
                std::array<double, 9>{ 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0 })
        {
            fail("equatorial ENU frame is not canonical");
        }

        const cugeo_proj_usd::Wgs84EnuFrame pole =
            cugeo_proj_usd::makeWgs84EnuFrame({ 90.0, 90.0, 0.0 });
        requireNear(pole.ecefOriginMetres[0], 0.0, 0.0, "polar ECEF X is not exact");
        requireNear(pole.ecefOriginMetres[1], 0.0, 0.0, "polar ECEF Y is not exact");
        requireNear(pole.ecefOriginMetres[2], semiMinor, 1.0e-9, "polar ECEF Z is wrong");
        if (pole.localAxisEcefRows !=
            std::array<double, 9>{ -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0 })
        {
            fail("polar ENU frame is not canonical");
        }

        const cugeo_proj_usd::Wgs84EnuFrame arbitrary =
            cugeo_proj_usd::makeWgs84EnuFrame({ 2.2945, 48.8584, 33.0 });
        for (int row = 0; row < 3; ++row)
        {
            for (int column = 0; column < 3; ++column)
            {
                requireNear(
                    dotRow(arbitrary.localAxisEcefRows, row, column),
                    row == column ? 1.0 : 0.0,
                    4.0e-16,
                    "ENU basis is not orthonormal"
                );
            }
        }
        const auto& basis = arbitrary.localAxisEcefRows;
        const auto negative = cugeo_proj_usd::makeWgs84EnuFrame({ -90.0, -90.0, -100.0 });
        if (negative.localAxisEcefRows !=
            std::array<double, 9>{ 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0 })
        {
            fail("negative polar basis is not canonical");
        }
        requireNear(negative.ecefOriginMetres[2], -semiMinor + 100.0, 1.0e-9,
                    "negative polar ECEF Z is wrong");
        const auto antimeridian = cugeo_proj_usd::makeWgs84EnuFrame({ -180.0, 0.0, -25.0 });
        if (antimeridian.localAxisEcefRows !=
                std::array<double, 9>{ 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0 } ||
            antimeridian.ecefOriginMetres != std::array<double, 3>{ -semiMajor + 25.0, 0.0, 0.0 } ||
            antimeridian.localAxisEcefRows != cugeo_proj_usd::makeWgs84EnuFrame(
                { 180.0, 0.0, -25.0 }).localAxisEcefRows)
        {
            fail("antimeridian frame is not canonical");
        }
        const double determinant =
            basis[0] * (basis[4] * basis[8] - basis[5] * basis[7]) -
            basis[1] * (basis[3] * basis[8] - basis[5] * basis[6]) +
            basis[2] * (basis[3] * basis[7] - basis[4] * basis[6]);
        requireNear(determinant, 1.0, 4.0e-16, "ENU basis is not right-handed");

        for (const cugeo_proj_usd::Wgs84EnuAnchor invalid : {
                 cugeo_proj_usd::Wgs84EnuAnchor{ 180.0001, 0.0, 0.0 },
                 cugeo_proj_usd::Wgs84EnuAnchor{ 0.0, 90.0001, 0.0 },
                 cugeo_proj_usd::Wgs84EnuAnchor{
                     0.0, 0.0, std::numeric_limits<double>::quiet_NaN()
                 },
             })
        {
            bool rejected = false;
            try
            {
                (void)cugeo_proj_usd::makeWgs84EnuFrame(invalid);
            }
            catch (const std::invalid_argument&)
            {
                rejected = true;
            }
            if (!rejected)
            {
                fail("invalid ENU anchor was accepted");
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
