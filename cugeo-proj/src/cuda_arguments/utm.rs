// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::cuda_arguments::ordered_finite;
use crate::generated::cuda_argument_layouts::{slot, variant};
use crate::operation::{CudaPlanWire, Method};
use crate::plan::Direction;
use crate::{Error, Result};

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UtmVariant {
    FixedZone = variant::utm::FIXED_ZONE,
    GeneralTmerc = variant::utm::GENERAL_TMERC,
}

/// Fixed WGS84 UTM arithmetic and forward-preparation semantics.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UtmProfile {
    /// Double-angle arithmetic with symmetric pole-tolerant preparation.
    DoubleAngle = variant::utm_arithmetic::DOUBLE_ANGLE,
    /// Auxiliary-latitude arithmetic with symmetric pole-tolerant preparation.
    AuxiliaryLatitude = variant::utm_arithmetic::AUXILIARY_LATITUDE,
    /// Auxiliary-latitude arithmetic with strict southern-pole preparation.
    AuxiliaryLatitudeSouthPoleStrict =
        variant::utm_arithmetic::AUXILIARY_LATITUDE_SOUTH_POLE_STRICT,
    /// Double-angle latitude series with a fused norm and series evaluation.
    DoubleAngleFused = variant::utm_arithmetic::DOUBLE_ANGLE_FUSED,
    /// Auxiliary-latitude series with a fused norm and series evaluation.
    AuxiliaryLatitudeFused = variant::utm_arithmetic::AUXILIARY_LATITUDE_FUSED,
    /// Fused auxiliary-latitude series with strict southern-pole preparation.
    AuxiliaryLatitudeSouthPoleStrictFused =
        variant::utm_arithmetic::AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED,
    /// Fused double-angle series with a loop-carried initial zero state.
    DoubleAngleFusedLoop = variant::utm_arithmetic::DOUBLE_ANGLE_FUSED_LOOP,
    /// Fused auxiliary-latitude series with a loop-carried initial zero state.
    AuxiliaryLatitudeFusedLoop = variant::utm_arithmetic::AUXILIARY_LATITUDE_FUSED_LOOP,
    /// Loop-carried fused series with strict southern-pole preparation.
    AuxiliaryLatitudeSouthPoleStrictFusedLoop =
        variant::utm_arithmetic::AUXILIARY_LATITUDE_SOUTH_POLE_STRICT_FUSED_LOOP,
}

#[cfg(test)]
thread_local! {
    static RUNTIME_SELECTION_QUERIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn runtime_selection_queries() -> usize {
    RUNTIME_SELECTION_QUERIES.with(std::cell::Cell::get)
}

impl UtmProfile {
    /// Select the profile of the loaded PROJ runtime at the caller's boundary.
    /// Caches unique matches and definitive missing-capability verdicts.
    /// Transient PROJ context, operation and probe failures remain retryable.
    pub fn current() -> Result<Self> {
        #[cfg(test)]
        RUNTIME_SELECTION_QUERIES.with(|count| count.set(count.get() + 1));
        static CURRENT: std::sync::OnceLock<Result<UtmProfile>> = std::sync::OnceLock::new();
        cached_utm_arithmetic(&CURRENT, Self::detect)
    }

    pub(crate) fn is_fused(self) -> bool {
        matches!(
            self,
            Self::DoubleAngleFused
                | Self::AuxiliaryLatitudeFused
                | Self::AuxiliaryLatitudeSouthPoleStrictFused
                | Self::DoubleAngleFusedLoop
                | Self::AuxiliaryLatitudeFusedLoop
                | Self::AuxiliaryLatitudeSouthPoleStrictFusedLoop
        )
    }

    pub(crate) fn is_double_angle(self) -> bool {
        matches!(
            self,
            Self::DoubleAngle | Self::DoubleAngleFused | Self::DoubleAngleFusedLoop
        )
    }

    pub(crate) fn is_loop_fused(self) -> bool {
        matches!(
            self,
            Self::DoubleAngleFusedLoop
                | Self::AuxiliaryLatitudeFusedLoop
                | Self::AuxiliaryLatitudeSouthPoleStrictFusedLoop
        )
    }

    fn fused_loop(self) -> Self {
        match self {
            Self::DoubleAngle => Self::DoubleAngleFusedLoop,
            Self::AuxiliaryLatitude => Self::AuxiliaryLatitudeFusedLoop,
            Self::AuxiliaryLatitudeSouthPoleStrict => {
                Self::AuxiliaryLatitudeSouthPoleStrictFusedLoop
            }
            _ => self,
        }
    }

    fn fused(self) -> Self {
        match self {
            Self::DoubleAngle => Self::DoubleAngleFused,
            Self::AuxiliaryLatitude => Self::AuxiliaryLatitudeFused,
            Self::AuxiliaryLatitudeSouthPoleStrict => Self::AuxiliaryLatitudeSouthPoleStrictFused,
            _ => self,
        }
    }

    pub(crate) fn preparation(self) -> crate::resolution::ForwardPreparation {
        use crate::resolution::ForwardPreparation;
        match self {
            Self::AuxiliaryLatitudeSouthPoleStrict
            | Self::AuxiliaryLatitudeSouthPoleStrictFused
            | Self::AuxiliaryLatitudeSouthPoleStrictFusedLoop => {
                ForwardPreparation::SouthPoleStrict
            }
            Self::DoubleAngle
            | Self::AuxiliaryLatitude
            | Self::DoubleAngleFused
            | Self::AuxiliaryLatitudeFused
            | Self::DoubleAngleFusedLoop
            | Self::AuxiliaryLatitudeFusedLoop => ForwardPreparation::Symmetric,
        }
    }

    fn detect() -> Result<Self> {
        let separate = if crate::proj::ProjTransform::runtime_version() >= (9, 7, 0) {
            use crate::resolution::ForwardPreparation;
            if ForwardPreparation::current() == ForwardPreparation::SouthPoleStrict {
                Self::AuxiliaryLatitudeSouthPoleStrict
            } else {
                Self::AuxiliaryLatitude
            }
        } else {
            Self::DoubleAngle
        };
        crate::proj::select_utm_arithmetic([separate, separate.fused(), separate.fused_loop()])
    }

    #[cfg(any(test, feature = "cuda"))]
    fn unpack(value: f64) -> Result<Self> {
        [
            Self::DoubleAngle,
            Self::AuxiliaryLatitude,
            Self::AuxiliaryLatitudeSouthPoleStrict,
            Self::DoubleAngleFused,
            Self::AuxiliaryLatitudeFused,
            Self::AuxiliaryLatitudeSouthPoleStrictFused,
            Self::DoubleAngleFusedLoop,
            Self::AuxiliaryLatitudeFusedLoop,
            Self::AuxiliaryLatitudeSouthPoleStrictFusedLoop,
        ]
        .into_iter()
        .find(|profile| value == *profile as u32 as f64)
        .ok_or_else(|| Error::Unsupported("unknown fixed-UTM arithmetic profile".into()))
    }
}

fn cached_utm_arithmetic(
    cache: &std::sync::OnceLock<Result<UtmProfile>>,
    detect: impl FnOnce() -> Result<UtmProfile>,
) -> Result<UtmProfile> {
    if let Some(outcome) = cache.get() {
        return outcome.clone();
    }
    let outcome = detect();
    if matches!(outcome, Ok(_) | Err(Error::Unsupported(_))) {
        cache.get_or_init(|| outcome).clone()
    } else {
        outcome
    }
}

#[cfg(test)]
mod runtime_cache_tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::OnceLock;

    #[test]
    fn transient_failures_are_retried_before_caching_a_match() {
        let cache = OnceLock::new();
        let attempts = Cell::new(0);
        for message in [
            "context allocation",
            "operation construction",
            "probe execution",
        ] {
            assert_eq!(
                cached_utm_arithmetic(&cache, || {
                    attempts.set(attempts.get() + 1);
                    Err(Error::Proj(message.into()))
                }),
                Err(Error::Proj(message.into()))
            );
            assert!(cache.get().is_none(), "transient failure became permanent");
        }
        assert_eq!(attempts.get(), 3);
        assert_eq!(
            cached_utm_arithmetic(&cache, || Ok(UtmProfile::DoubleAngle)),
            Ok(UtmProfile::DoubleAngle)
        );
        assert_eq!(
            cached_utm_arithmetic(&cache, || panic!("cached match reprobed")),
            Ok(UtmProfile::DoubleAngle)
        );
    }

    #[test]
    fn definitive_missing_capability_is_cached() {
        let cache = OnceLock::new();
        let verdict = Err(Error::Unsupported("no unique arithmetic match".into()));
        assert_eq!(cached_utm_arithmetic(&cache, || verdict.clone()), verdict);
        assert_eq!(
            cached_utm_arithmetic(&cache, || panic!("definitive verdict reprobed")),
            verdict
        );
    }
}

#[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FixedUtmParameters {
    pub arithmetic: UtmProfile,
    pub zone: u8,
    pub south: bool,
}

#[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
impl FixedUtmParameters {
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn unpack(wire: &CudaPlanWire) -> Result<(Self, Direction)> {
        if wire.method != Method::Utm as u32
            || wire.variant != UtmVariant::FixedZone as u32
            || wire.parameters[slot::utm_fixed::ELLIPSOID]
                != f64::from(variant::utm_ellipsoid::WGS84)
        {
            return Err(Error::Unsupported(
                "CUDA stage is not fixed-zone WGS84/UTM".into(),
            ));
        }
        let direction = match wire.direction {
            value if value == Direction::Forward as u32 => Direction::Forward,
            value if value == Direction::Inverse as u32 => Direction::Inverse,
            _ => {
                return Err(Error::InvalidArgument(
                    "fixed-zone UTM stage has an invalid direction".into(),
                ))
            }
        };
        let zone = wire.parameters[slot::utm_fixed::ZONE];
        let south = wire.parameters[slot::utm_fixed::SOUTH];
        if !zone.is_finite()
            || zone.fract() != 0.0
            || !(1.0..=60.0).contains(&zone)
            || !matches!(south, 0.0 | 1.0)
        {
            return Err(Error::InvalidArgument(
                "fixed-zone UTM stage has an invalid zone or hemisphere".into(),
            ));
        }
        Ok((
            Self {
                arithmetic: UtmProfile::unpack(
                    wire.parameters[slot::utm_fixed::ARITHMETIC_PROFILE],
                )?,
                zone: zone as u8,
                south: south != 0.0,
            },
            direction,
        ))
    }

    pub fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        let mut wire = fixed_zone_wire(
            variant::utm_ellipsoid::WGS84,
            self.zone,
            self.south,
            direction,
        )?;
        wire.parameters[slot::utm_fixed::ARITHMETIC_PROFILE] = self.arithmetic as u32 as f64;
        Ok(wire)
    }
}

/// A fixed-zone GRS80 UTM stage. Its arithmetic slot stays 0, which the CUDA
/// kernel rejects, until [`resolve_runtime_arithmetic`] sets it.
pub(crate) fn pack_grs80_zone(zone: u8, south: bool, direction: Direction) -> Result<CudaPlanWire> {
    fixed_zone_wire(variant::utm_ellipsoid::GRS80, zone, south, direction)
}

fn fixed_zone_wire(
    ellipsoid: u32,
    zone: u8,
    south: bool,
    direction: Direction,
) -> Result<CudaPlanWire> {
    if !(1..=60).contains(&zone) {
        return Err(Error::InvalidArgument("UTM zone must be in 1..=60".into()));
    }
    let mut wire = CudaPlanWire::new(Method::Utm, direction as u32);
    wire.variant = UtmVariant::FixedZone as u32;
    wire.parameters[slot::utm_fixed::ZONE] = f64::from(zone);
    wire.parameters[slot::utm_fixed::SOUTH] = u8::from(south).into();
    wire.parameters[slot::utm_fixed::ELLIPSOID] = f64::from(ellipsoid);
    Ok(wire)
}

/// `wire` with the loaded PROJ runtime's arithmetic when it is a fixed-zone
/// UTM stage packed without one; any other wire unchanged.
#[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
pub(crate) fn resolve_runtime_arithmetic(mut wire: CudaPlanWire) -> Result<CudaPlanWire> {
    if wire.method == Method::Utm as u32
        && wire.variant == UtmVariant::FixedZone as u32
        && wire.parameters[slot::utm_fixed::ARITHMETIC_PROFILE] == 0.0
    {
        wire.parameters[slot::utm_fixed::ARITHMETIC_PROFILE] =
            f64::from(UtmProfile::current()? as u32);
    }
    Ok(wire)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct UtmCoefficients {
    pub qn: f64,
    pub gaussian_to_geodetic: [f64; 6],
    pub geodetic_to_gaussian: [f64; 6],
    pub ellipsoidal_to_spherical: [f64; 6],
    pub spherical_to_ellipsoidal: [f64; 6],
}

include!("utm_coefficients.rs");
include!("utm_coefficient_bounds.rs");

#[cfg(test)]
mod coefficient_bounds_tests {
    use super::*;

    #[test]
    fn enclosures_contain_the_independent_bernstein_oracle_and_coordinate_points() {
        let fixture = include_str!("../../tests/fixtures/utm_coefficient_bounds.json");
        let expected: UtmCoefficientBounds = serde_json::from_str(fixture).unwrap();
        let actual = wgs84_utm_coefficient_bounds();
        let point = wgs84_utm_coefficients();
        let contains = |got: [f64; 2], want: [f64; 2], coordinate: f64| {
            assert!(got.iter().chain(want.iter()).all(|value| value.is_finite()));
            assert!(want[0] <= want[1]);
            assert!(
                got[0] <= want[0] && got[1] >= want[1],
                "{got:?} excludes {want:?}"
            );
            assert!(got[0] <= coordinate && coordinate <= got[1]);
        };
        assert!(actual.qn[0] > 0.0);
        contains(actual.qn, expected.qn, point.qn);
        for (got, want, coordinates) in [
            (
                actual.gaussian_to_geodetic,
                expected.gaussian_to_geodetic,
                point.gaussian_to_geodetic,
            ),
            (
                actual.geodetic_to_gaussian,
                expected.geodetic_to_gaussian,
                point.geodetic_to_gaussian,
            ),
            (
                actual.ellipsoidal_to_spherical,
                expected.ellipsoidal_to_spherical,
                point.ellipsoidal_to_spherical,
            ),
            (
                actual.spherical_to_ellipsoidal,
                expected.spherical_to_ellipsoidal,
                point.spherical_to_ellipsoidal,
            ),
        ] {
            for ((got, want), coordinate) in got.into_iter().zip(want).zip(coordinates) {
                contains(got, want, coordinate);
            }
        }
        for broken in ["{}", "null", "{\"qn\":[]}"] {
            assert!(serde_json::from_str::<UtmCoefficientBounds>(broken).is_err());
        }
        let mut unknown: serde_json::Value = serde_json::from_str(fixture).unwrap();
        unknown["unknown"] = serde_json::json!([0, 0]);
        assert!(serde_json::from_value::<UtmCoefficientBounds>(unknown).is_err());
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GeneralTmercParameters {
    pub semi_major_metres: f64,
    pub flattening: f64,
    pub scale_factor: f64,
    pub central_meridian_radians: f64,
    pub latitude_origin_radians: f64,
    pub false_easting_metres: f64,
    pub false_northing_metres: f64,
    pub x_unit_to_metre: f64,
    pub y_unit_to_metre: f64,
    pub forward_longitude_degrees: (f64, f64),
    pub forward_latitude_degrees: (f64, f64),
    pub inverse_x: (f64, f64),
    pub inverse_y: (f64, f64),
    pub normalized_meridian_quadrant: f64,
    pub normalized_origin_northing: f64,
    pub gaussian_to_geodetic: [f64; 6],
    pub geodetic_to_gaussian: [f64; 6],
    pub ellipsoidal_to_spherical: [f64; 6],
    pub spherical_to_ellipsoidal: [f64; 6],
    pub forward_delta_longitude_degrees: (f64, f64),
    pub normalized_easting_limit: f64,
    pub central_meridian_degrees: f64,
    pub origin_meridian: f64,
}

impl GeneralTmercParameters {
    pub fn pack(self, direction: Direction) -> Result<CudaPlanWire> {
        let scalars = [
            self.semi_major_metres,
            self.flattening,
            self.scale_factor,
            self.central_meridian_radians,
            self.latitude_origin_radians,
            self.false_easting_metres,
            self.false_northing_metres,
            self.x_unit_to_metre,
            self.y_unit_to_metre,
            self.normalized_meridian_quadrant,
            self.normalized_origin_northing,
            self.normalized_easting_limit,
            self.central_meridian_degrees,
            self.origin_meridian,
        ];
        if direction == Direction::Composition
            || scalars.iter().any(|value| !value.is_finite())
            || self.semi_major_metres <= 0.0
            || !(0.0..1.0).contains(&self.flattening)
            || self.scale_factor <= 0.0
            || self.x_unit_to_metre == 0.0
            || self.y_unit_to_metre == 0.0
            || !ordered_finite(self.forward_longitude_degrees)
            || !ordered_finite(self.forward_latitude_degrees)
            || !ordered_finite(self.inverse_x)
            || !ordered_finite(self.inverse_y)
            || !ordered_finite(self.forward_delta_longitude_degrees)
            || self
                .gaussian_to_geodetic
                .iter()
                .chain(self.geodetic_to_gaussian.iter())
                .chain(self.ellipsoidal_to_spherical.iter())
                .chain(self.spherical_to_ellipsoidal.iter())
                .any(|value| !value.is_finite())
        {
            return Err(Error::InvalidArgument(
                "invalid general Transverse Mercator CUDA parameters".into(),
            ));
        }
        let mut wire = CudaPlanWire::new(Method::Utm, direction as u32);
        wire.variant = UtmVariant::GeneralTmerc as u32;
        let p = &mut wire.parameters;
        p[slot::tmerc_general::SEMI_MAJOR_METRES] = self.semi_major_metres;
        p[slot::tmerc_general::FLATTENING] = self.flattening;
        p[slot::tmerc_general::SCALE_FACTOR] = self.scale_factor;
        p[slot::tmerc_general::CENTRAL_MERIDIAN_RADIANS] = self.central_meridian_radians;
        p[slot::tmerc_general::LATITUDE_ORIGIN_RADIANS] = self.latitude_origin_radians;
        p[slot::tmerc_general::FALSE_EASTING_METRES] = self.false_easting_metres;
        p[slot::tmerc_general::FALSE_NORTHING_METRES] = self.false_northing_metres;
        p[slot::tmerc_general::X_UNIT_TO_METRE] = self.x_unit_to_metre;
        p[slot::tmerc_general::Y_UNIT_TO_METRE] = self.y_unit_to_metre;
        p[slot::tmerc_general::FORWARD_LONGITUDE_MIN_DEGREES] = self.forward_longitude_degrees.0;
        p[slot::tmerc_general::FORWARD_LONGITUDE_MAX_DEGREES] = self.forward_longitude_degrees.1;
        p[slot::tmerc_general::FORWARD_LATITUDE_MIN_DEGREES] = self.forward_latitude_degrees.0;
        p[slot::tmerc_general::FORWARD_LATITUDE_MAX_DEGREES] = self.forward_latitude_degrees.1;
        p[slot::tmerc_general::INVERSE_X_MIN] = self.inverse_x.0;
        p[slot::tmerc_general::INVERSE_X_MAX] = self.inverse_x.1;
        p[slot::tmerc_general::INVERSE_Y_MIN] = self.inverse_y.0;
        p[slot::tmerc_general::INVERSE_Y_MAX] = self.inverse_y.1;
        p[slot::tmerc_general::NORMALIZED_MERIDIAN_QUADRANT] = self.normalized_meridian_quadrant;
        p[slot::tmerc_general::NORMALIZED_ORIGIN_NORTHING] = self.normalized_origin_northing;
        p[slot::tmerc_general::GAUSSIAN_TO_GEODETIC_0
            ..=slot::tmerc_general::GAUSSIAN_TO_GEODETIC_5]
            .copy_from_slice(&self.gaussian_to_geodetic);
        p[slot::tmerc_general::GEODETIC_TO_GAUSSIAN_0
            ..=slot::tmerc_general::GEODETIC_TO_GAUSSIAN_5]
            .copy_from_slice(&self.geodetic_to_gaussian);
        p[slot::tmerc_general::ELLIPSOIDAL_TO_SPHERICAL_0
            ..=slot::tmerc_general::ELLIPSOIDAL_TO_SPHERICAL_5]
            .copy_from_slice(&self.ellipsoidal_to_spherical);
        p[slot::tmerc_general::SPHERICAL_TO_ELLIPSOIDAL_0
            ..=slot::tmerc_general::SPHERICAL_TO_ELLIPSOIDAL_5]
            .copy_from_slice(&self.spherical_to_ellipsoidal);
        p[slot::tmerc_general::FORWARD_DELTA_LONGITUDE_MIN_DEGREES] =
            self.forward_delta_longitude_degrees.0;
        p[slot::tmerc_general::FORWARD_DELTA_LONGITUDE_MAX_DEGREES] =
            self.forward_delta_longitude_degrees.1;
        p[slot::tmerc_general::NORMALIZED_EASTING_LIMIT] = self.normalized_easting_limit;
        p[slot::tmerc_general::CENTRAL_MERIDIAN_DEGREES] = self.central_meridian_degrees;
        p[slot::tmerc_general::ORIGIN_MERIDIAN] = self.origin_meridian;
        Ok(wire)
    }
}
