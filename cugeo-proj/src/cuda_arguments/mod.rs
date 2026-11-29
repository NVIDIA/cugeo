// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod conformal;
mod cylindrical;
mod equal_area;
mod repair;
mod specialized;
mod utm;
mod world;

pub(crate) use conformal::{
    ConformalCommon, ConformalParameters, ConformalSetup, LambertConformalConicSetup,
    PolarStereographicSetup,
};
pub(crate) use cylindrical::{CylindricalParameters, CylindricalProfile};
pub(crate) use equal_area::{
    AlbersProfile, CylindricalEqualAreaProfile, EqualAreaCommon, EqualAreaParameters,
    EqualAreaSetup, LaeaMode,
};
pub(crate) use repair::{
    ObliqueStereographicParameters, ObliqueStereographicVariant, WinkelTripelParameters,
    WinkelTripelVariant,
};
pub(crate) use specialized::{
    GeostationaryParameters, GeostationarySweep, KrovakOrientation, KrovakParameters,
    ObliqueMercatorParameters, ObliqueMercatorVariant,
};
pub use utm::UtmProfile;
pub(crate) use utm::{pack_grs80_zone, GeneralTmercParameters, UtmVariant};
#[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
pub(crate) use utm::{resolve_runtime_arithmetic, FixedUtmParameters};
pub(crate) use utm::{
    wgs84_utm_coefficient_bounds, wgs84_utm_coefficients, UTM_MAXIMUM_CONFORMAL_EASTING,
};
pub(crate) use world::{
    AzimuthalParameters, AzimuthalProfile, RobinsonParameters, SinusoidalParameters,
    WorldParameters, WorldProfile,
};

#[derive(Clone, Copy, Debug)]
pub(crate) struct DomainBounds {
    pub longitude_degrees: (f64, f64),
    pub latitude_degrees: (f64, f64),
    pub projected_x: (f64, f64),
    pub projected_y: (f64, f64),
}

impl DomainBounds {
    pub(crate) fn is_valid(self) -> bool {
        ordered_finite(self.longitude_degrees)
            && ordered_finite(self.latitude_degrees)
            && ordered_finite(self.projected_x)
            && ordered_finite(self.projected_y)
    }
}

pub(crate) fn ordered_finite(bounds: (f64, f64)) -> bool {
    bounds.0.is_finite() && bounds.1.is_finite() && bounds.0 <= bounds.1
}

#[cfg(test)]
pub(crate) use utm::runtime_selection_queries;
