// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod azimuthal;

use crate::cuda_arguments::UtmVariant;
use crate::generated::cuda_argument_layouts::{slot, variant};
use crate::lowering::ProjectionProfile;
use crate::math::{engsager_easting, normalize_longitude_delta};
use crate::operation::Method;
use crate::plan::Direction;
use crate::resolution::RowFailure;
use crate::{Error, Result};
use azimuthal::{AzimuthalForward, AzimuthalInverse};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Bounds {
    lower: f64,
    upper: f64,
}

impl Bounds {
    fn new(lower: f64, upper: f64) -> Self {
        Self { lower, upper }
    }

    fn contains(self, value: f64) -> bool {
        (self.lower..=self.upper).contains(&value)
    }

    fn snap(self, value: f64) -> f64 {
        if self.contains(value) {
            return value;
        }
        let tolerance = 64.0 * f64::EPSILON * self.lower.abs().max(self.upper.abs()).max(1.0);
        if value < self.lower && self.lower - value <= tolerance {
            self.lower
        } else if value > self.upper && value - self.upper <= tolerance {
            self.upper
        } else {
            value
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Rectangle {
    first: Bounds,
    second: Bounds,
}

impl Rectangle {
    fn contains(self, first: f64, second: f64) -> bool {
        self.first.contains(first) && self.second.contains(second)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum GeographicDomain {
    ReferenceAlgorithm,
    Rectangle(Rectangle),
    GeneralTransverseMercator {
        rectangle: Rectangle,
        zone_delta_degrees: Bounds,
        central_meridian_degrees: f64,
        /// The geodetic-to-Gaussian and spherical-to-ellipsoidal series and
        /// the closed normalized easting limit of PROJ's exact_e_fwd.
        cbg: [f64; 6],
        gtu: [f64; 6],
        easting_limit: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum InputDomain {
    ReferenceAlgorithm,
    Geographic,
    Rectangles {
        primary: Rectangle,
        alternative: Option<Rectangle>,
    },
    LaeaForward {
        rectangle: Rectangle,
        central_meridian_radians: f64,
        origin_latitude_radians: f64,
    },
    LaeaInverse {
        rectangle: Rectangle,
        false_easting_metres: f64,
        false_northing_metres: f64,
        semi_major_metres: f64,
        axis_adjustment: f64,
        normalized_authalic_radius: f64,
    },
    ProjectedDisk {
        rectangle: Rectangle,
        false_easting_metres: f64,
        false_northing_metres: f64,
        maximum_radius_metres: f64,
    },
    AzimuthalForward(AzimuthalForward),
    AzimuthalInverse(AzimuthalInverse),
    GeostationaryInverse(GeostationaryInverse),
}

/// The host-side row domain of one lowered projection stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HostDomain {
    geographic: GeographicDomain,
    input: InputDomain,
    /// The device inverse kernel snaps a recovered coordinate within
    /// 64 epsilon, scaled by the larger bound magnitude, of a rectangular
    /// geographic boundary onto it.
    snaps_rectangle: bool,
}

impl HostDomain {
    /// Prove containment of a closed rectangle in domains that are themselves
    /// rectangular or have no additional bound. Other domains have no such proof.
    pub(crate) fn input_rectangle_contains(&self, bounds: [f64; 4]) -> Option<bool> {
        let contains = |rectangle: Rectangle| {
            rectangle.contains(bounds[0], bounds[1]) && rectangle.contains(bounds[2], bounds[3])
        };
        match self.input {
            InputDomain::ReferenceAlgorithm => Some(true),
            InputDomain::Geographic => self.geographic_rectangle_contains(bounds),
            InputDomain::Rectangles {
                primary,
                alternative,
            } => Some(contains(primary) || alternative.is_some_and(contains)),
            _ => None,
        }
    }

    pub(crate) fn geographic_rectangle_contains(&self, bounds: [f64; 4]) -> Option<bool> {
        match self.geographic {
            GeographicDomain::ReferenceAlgorithm => Some(true),
            GeographicDomain::Rectangle(rectangle) => Some(
                rectangle.contains(bounds[0], bounds[1])
                    && rectangle.contains(bounds[2], bounds[3]),
            ),
            _ => None,
        }
    }

    pub(crate) fn new(profile: &ProjectionProfile) -> Result<Self> {
        if profile.direction == Direction::Composition {
            return Err(Error::Unsupported(format!(
                "profile {} has no single-stage direction",
                profile.profile_id
            )));
        }
        let domain = DomainFields { profile };
        let general_tmerc = profile.method == Method::Utm
            && profile
                .cuda
                .as_ref()
                .is_some_and(|wire| wire.variant == UtmVariant::GeneralTmerc as u32);
        let geographic = if general_tmerc {
            use slot::tmerc_general as tm;
            let p = &profile
                .cuda
                .as_ref()
                .expect("non-fixed projection parameters")
                .parameters;
            let series = |first: usize| -> [f64; 6] { std::array::from_fn(|k| p[first + k]) };
            GeographicDomain::GeneralTransverseMercator {
                rectangle: Rectangle {
                    first: domain.bounds("longitude_representation_degrees")?,
                    second: domain.bounds("latitude_degrees")?,
                },
                zone_delta_degrees: domain.bounds("zone_delta_degrees")?,
                central_meridian_degrees: p[tm::CENTRAL_MERIDIAN_DEGREES],
                cbg: series(tm::GEODETIC_TO_GAUSSIAN_0),
                gtu: series(tm::SPHERICAL_TO_ELLIPSOIDAL_0),
                easting_limit: p[tm::NORMALIZED_EASTING_LIMIT],
            }
        } else if profile.method == Method::Utm {
            GeographicDomain::ReferenceAlgorithm
        } else {
            let longitude = match domain.optional_bounds("longitude_representation_degrees")? {
                Some(bounds) => bounds,
                None => domain.bounds("longitude_degrees")?,
            };
            GeographicDomain::Rectangle(Rectangle {
                first: longitude,
                second: domain.bounds("latitude_degrees")?,
            })
        };
        let input = if profile.method == Method::Utm && !general_tmerc {
            InputDomain::ReferenceAlgorithm
        } else {
            match profile.direction {
                Direction::Forward => forward_input(profile)?,
                Direction::Inverse => inverse_input(profile, &domain, general_tmerc)?,
                Direction::Composition => unreachable!(),
            }
        };
        let snaps_rectangle = matches!(
            profile.method,
            Method::LambertConformalConic
                | Method::PolarStereographic
                | Method::ObliqueStereographic
                | Method::ObliqueMercator
                | Method::Krovak
                | Method::Geostationary
        );
        Ok(Self {
            geographic,
            input,
            snaps_rectangle,
        })
    }

    #[cfg(test)]
    pub(crate) fn input_contains(&self, first: f64, second: f64) -> bool {
        self.input_rejection(Direction::Forward, first, second)
            .is_none()
    }

    /// The cause of a row outside the stage's input domain, `None` inside it:
    /// `OutsideOperationDomain` where the check shows that PROJ rejects the
    /// row too, `OutsideImplementationLimits` where PROJ may answer it. A
    /// forward input is geographic degrees, any other projected units.
    /// The CUDA kernels classify each check with the same rule.
    pub(crate) fn input_rejection(
        &self,
        direction: Direction,
        first: f64,
        second: f64,
    ) -> Option<RowFailure> {
        let bound = || match direction {
            Direction::Forward => self.forward_bound_failure(first, second),
            Direction::Inverse | Direction::Composition => RowFailure::OutsideImplementationLimits,
        };
        let limits = |inside: bool| (!inside).then_some(RowFailure::OutsideImplementationLimits);
        match self.input {
            InputDomain::ReferenceAlgorithm => None,
            InputDomain::Geographic => (!self.geographic_contains(first, second)).then(bound),
            InputDomain::Rectangles {
                primary,
                alternative,
            } => (!(primary.contains(first, second)
                || alternative.is_some_and(|rectangle| rectangle.contains(first, second))))
            .then(bound),
            InputDomain::LaeaForward {
                rectangle,
                central_meridian_radians,
                origin_latitude_radians,
            } => {
                if !rectangle.contains(first, second) {
                    return Some(bound());
                }
                let phi = second.to_radians();
                let mut lam = first.to_radians() - central_meridian_radians;
                if lam < -std::f64::consts::PI {
                    lam += std::f64::consts::TAU;
                } else if lam > std::f64::consts::PI {
                    lam -= std::f64::consts::TAU;
                }
                // PROJ's laea rejects the antipode of the centre (its
                // fabs(b) < EPS10 test), a wider band than these 4 ulps.
                (within_ulps(phi, -origin_latitude_radians, 4.0)
                    && within_ulps(lam.abs(), std::f64::consts::PI, 4.0))
                .then_some(RowFailure::OutsideOperationDomain)
            }
            InputDomain::LaeaInverse {
                rectangle,
                false_easting_metres,
                false_northing_metres,
                semi_major_metres,
                axis_adjustment,
                normalized_authalic_radius,
            } => limits(
                rectangle.contains(first, second) && {
                    let normalized_x = (first - false_easting_metres) / semi_major_metres;
                    let normalized_y = (second - false_northing_metres) / semi_major_metres;
                    precise_hypot(
                        normalized_x / axis_adjustment,
                        normalized_y * axis_adjustment,
                    ) < 2.0 * normalized_authalic_radius
                },
            ),
            InputDomain::ProjectedDisk {
                rectangle,
                false_easting_metres,
                false_northing_metres,
                maximum_radius_metres,
            } => limits(
                rectangle.contains(first, second)
                    && (first - false_easting_metres).hypot(second - false_northing_metres)
                        <= maximum_radius_metres,
            ),
            InputDomain::AzimuthalForward(domain) => domain.rejection(first, second),
            InputDomain::AzimuthalInverse(domain) => domain.rejection(first, second),
            InputDomain::GeostationaryInverse(domain) => domain.rejection(first, second),
        }
    }

    pub(crate) fn geographic_contains(&self, longitude: f64, latitude: f64) -> bool {
        match self.geographic {
            GeographicDomain::ReferenceAlgorithm => true,
            GeographicDomain::Rectangle(rectangle) => rectangle.contains(longitude, latitude),
            GeographicDomain::GeneralTransverseMercator {
                rectangle,
                zone_delta_degrees,
                central_meridian_degrees,
                ..
            } => {
                rectangle.contains(longitude, latitude)
                    && zone_delta_degrees.contains(normalize_longitude_delta(
                        longitude,
                        central_meridian_degrees,
                    ))
            }
        }
    }

    pub(crate) fn snap_derived_geographic(&self, value: (f64, f64)) -> (f64, f64) {
        if matches!(
            self.geographic,
            GeographicDomain::GeneralTransverseMercator { .. }
        ) {
            self.snap_geographic(value)
        } else {
            value
        }
    }

    /// Snaps a recovered geographic coordinate onto an adjacent boundary
    /// where the profile's device inverse kernel does: general Transverse
    /// Mercator, conformal (LCC, polar stereographic), oblique stereographic,
    /// oblique Mercator, Krovak and geostationary rectangles. Other profiles
    /// return it unchanged.
    pub(crate) fn snap_geographic(&self, (longitude, latitude): (f64, f64)) -> (f64, f64) {
        match self.geographic {
            GeographicDomain::GeneralTransverseMercator { rectangle, .. } => (
                rectangle.first.snap(longitude),
                rectangle.second.snap(latitude),
            ),
            GeographicDomain::Rectangle(rectangle) if self.snaps_rectangle => (
                rectangle.first.snap(longitude),
                rectangle.second.snap(latitude),
            ),
            _ => (longitude, latitude),
        }
    }
}

struct DomainFields<'a> {
    profile: &'a ProjectionProfile,
}

impl DomainFields<'_> {
    fn optional_bounds(&self, key: &str) -> Result<Option<Bounds>> {
        let Some(value) = self.profile.domain.get(key) else {
            return Ok(None);
        };
        let bounds = value
            .as_array()
            .filter(|values| values.len() == 2)
            .and_then(|values| Some(Bounds::new(values[0].as_f64()?, values[1].as_f64()?)))
            .filter(|bounds| bounds.lower <= bounds.upper)
            .ok_or_else(|| {
                Error::Unsupported(format!(
                    "profile {} has a malformed {key} domain",
                    self.profile.profile_id
                ))
            })?;
        Ok(Some(bounds))
    }

    fn bounds(&self, key: &str) -> Result<Bounds> {
        self.optional_bounds(key)?.ok_or_else(|| {
            Error::Unsupported(format!(
                "profile {} has no {key} domain",
                self.profile.profile_id
            ))
        })
    }

    fn rectangle(&self, first: &str, second: &str) -> Result<Option<Rectangle>> {
        match (self.optional_bounds(first)?, self.optional_bounds(second)?) {
            (Some(first), Some(second)) => Ok(Some(Rectangle { first, second })),
            (None, None) => Ok(None),
            _ => Err(Error::Unsupported(format!(
                "profile {} has only one of {first} and {second}",
                self.profile.profile_id
            ))),
        }
    }
}

fn slot_bounds(profile: &ProjectionProfile, lower: usize, upper: usize) -> Bounds {
    Bounds::new(
        profile
            .cuda
            .as_ref()
            .expect("non-fixed projection parameters")
            .parameters[lower],
        profile
            .cuda
            .as_ref()
            .expect("non-fixed projection parameters")
            .parameters[upper],
    )
}

fn laea_uses_family_domain(profile: &ProjectionProfile) -> bool {
    profile.method == Method::LambertAzimuthalEqualArea
        && (profile
            .cuda
            .as_ref()
            .expect("non-fixed projection parameters")
            .variant
            <= 1
            || profile
                .cuda
                .as_ref()
                .expect("non-fixed projection parameters")
                .variant
                == variant::lambert_azimuthal_equal_area::CUSTOM_WGS84_OBLIQUE)
}

fn forward_input(profile: &ProjectionProfile) -> Result<InputDomain> {
    use slot::{equal_area_laea as laea, oblique_stereographic as sterea, winkel_tripel as wintri};
    Ok(match profile.method {
        Method::LambertAzimuthalEqualArea if laea_uses_family_domain(profile) => {
            InputDomain::LaeaForward {
                rectangle: Rectangle {
                    first: slot_bounds(
                        profile,
                        laea::FORWARD_LONGITUDE_MIN_DEGREES,
                        laea::FORWARD_LONGITUDE_MAX_DEGREES,
                    ),
                    second: slot_bounds(
                        profile,
                        laea::FORWARD_LATITUDE_MIN_DEGREES,
                        laea::FORWARD_LATITUDE_MAX_DEGREES,
                    ),
                },
                central_meridian_radians: profile
                    .cuda
                    .as_ref()
                    .expect("non-fixed projection parameters")
                    .parameters[laea::CENTRAL_MERIDIAN_RADIANS],
                origin_latitude_radians: profile
                    .cuda
                    .as_ref()
                    .expect("non-fixed projection parameters")
                    .parameters[laea::GEODETIC_ORIGIN_LATITUDE_RADIANS],
            }
        }
        Method::ObliqueStereographic => InputDomain::Rectangles {
            primary: Rectangle {
                first: slot_bounds(
                    profile,
                    sterea::FORWARD_LONGITUDE_MIN_DEGREES,
                    sterea::FORWARD_LONGITUDE_MAX_DEGREES,
                ),
                second: slot_bounds(
                    profile,
                    sterea::FORWARD_LATITUDE_MIN_DEGREES,
                    sterea::FORWARD_LATITUDE_MAX_DEGREES,
                ),
            },
            alternative: None,
        },
        Method::WinkelTripel => InputDomain::Rectangles {
            primary: Rectangle {
                first: slot_bounds(
                    profile,
                    wintri::FORWARD_LONGITUDE_MIN_DEGREES,
                    wintri::FORWARD_LONGITUDE_MAX_DEGREES,
                ),
                second: slot_bounds(
                    profile,
                    wintri::FORWARD_LATITUDE_MIN_DEGREES,
                    wintri::FORWARD_LATITUDE_MAX_DEGREES,
                ),
            },
            alternative: None,
        },
        Method::Orthographic | Method::Gnomonic | Method::AzimuthalEquidistant => {
            InputDomain::AzimuthalForward(AzimuthalForward::new(profile))
        }
        _ => InputDomain::Geographic,
    })
}

fn inverse_input(
    profile: &ProjectionProfile,
    domain: &DomainFields<'_>,
    general_tmerc: bool,
) -> Result<InputDomain> {
    use slot::{equal_area_laea as laea, oblique_stereographic as sterea, winkel_tripel as wintri};
    let parameters = &profile
        .cuda
        .as_ref()
        .expect("non-fixed projection parameters")
        .parameters;
    Ok(match profile.method {
        Method::LambertAzimuthalEqualArea if laea_uses_family_domain(profile) => {
            InputDomain::LaeaInverse {
                rectangle: Rectangle {
                    first: slot_bounds(
                        profile,
                        laea::INVERSE_X_MIN_METRES,
                        laea::INVERSE_X_MAX_METRES,
                    ),
                    second: slot_bounds(
                        profile,
                        laea::INVERSE_Y_MIN_METRES,
                        laea::INVERSE_Y_MAX_METRES,
                    ),
                },
                false_easting_metres: parameters[laea::FALSE_EASTING_METRES],
                false_northing_metres: parameters[laea::FALSE_NORTHING_METRES],
                semi_major_metres: parameters[laea::SEMI_MAJOR_METRES],
                axis_adjustment: parameters[laea::AXIS_ADJUSTMENT],
                normalized_authalic_radius: parameters[laea::NORMALIZED_AUTHALIC_RADIUS],
            }
        }
        Method::ObliqueStereographic => InputDomain::ProjectedDisk {
            rectangle: Rectangle {
                first: slot_bounds(
                    profile,
                    sterea::INVERSE_X_MIN_METRES,
                    sterea::INVERSE_X_MAX_METRES,
                ),
                second: slot_bounds(
                    profile,
                    sterea::INVERSE_Y_MIN_METRES,
                    sterea::INVERSE_Y_MAX_METRES,
                ),
            },
            false_easting_metres: parameters[sterea::FALSE_EASTING_METRES],
            false_northing_metres: parameters[sterea::FALSE_NORTHING_METRES],
            maximum_radius_metres: parameters[sterea::MAXIMUM_PROJECTED_RADIUS_METRES],
        },
        Method::WinkelTripel => InputDomain::Rectangles {
            primary: Rectangle {
                first: slot_bounds(
                    profile,
                    wintri::INVERSE_X_MIN_METRES,
                    wintri::INVERSE_X_MAX_METRES,
                ),
                second: slot_bounds(
                    profile,
                    wintri::INVERSE_Y_MIN_METRES,
                    wintri::INVERSE_Y_MAX_METRES,
                ),
            },
            alternative: None,
        },
        Method::Orthographic | Method::Gnomonic | Method::AzimuthalEquidistant => {
            InputDomain::AzimuthalInverse(AzimuthalInverse::new(profile))
        }
        Method::Geostationary => {
            InputDomain::GeostationaryInverse(GeostationaryInverse::new(profile)?)
        }
        Method::Krovak => InputDomain::Rectangles {
            primary: Rectangle {
                first: domain.bounds("inverse_first_ordinate_metres")?,
                second: domain.bounds("inverse_second_ordinate_metres")?,
            },
            alternative: None,
        },
        _ => {
            let native = domain.rectangle("inverse_x_native_units", "inverse_y_native_units")?;
            let metres = if general_tmerc {
                None
            } else {
                domain.rectangle("inverse_easting_metres", "inverse_northing_metres")?
            };
            match (metres, native) {
                (Some(primary), alternative) => InputDomain::Rectangles {
                    primary,
                    alternative,
                },
                (None, Some(primary)) => InputDomain::Rectangles {
                    primary,
                    alternative: None,
                },
                (None, None) => {
                    return Err(Error::Unsupported(format!(
                        "profile {} has no projected input domain",
                        profile.profile_id
                    )))
                }
            }
        }
    })
}

/// The qualified inverse limb band of the geostationary kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
struct GeostationaryInverse {
    rectangle: Rectangle,
    false_easting_metres: f64,
    false_northing_metres: f64,
    satellite_height_metres: f64,
    sweep_x: bool,
    ellipsoid_ratio: f64,
    normalized_c: f64,
    minimum_discriminant: f64,
}

impl GeostationaryInverse {
    fn new(profile: &ProjectionProfile) -> Result<Self> {
        use slot::geostationary as slots;
        let p = &profile
            .cuda
            .as_ref()
            .expect("non-fixed projection parameters")
            .parameters;
        let sweep_x = match profile
            .cuda
            .as_ref()
            .expect("non-fixed projection parameters")
            .variant
        {
            variant::geostationary_sweep::X => true,
            variant::geostationary_sweep::Y => false,
            other => {
                return Err(Error::Unsupported(format!(
                    "profile {} has unknown geostationary sweep {other}",
                    profile.profile_id
                )))
            }
        };
        let a_over_distance = p[slots::SEMI_MAJOR_METRES] / p[slots::SATELLITE_DISTANCE_METRES];
        Ok(Self {
            rectangle: Rectangle {
                first: slot_bounds(
                    profile,
                    slots::INVERSE_X_MIN_METRES,
                    slots::INVERSE_X_MAX_METRES,
                ),
                second: slot_bounds(
                    profile,
                    slots::INVERSE_Y_MIN_METRES,
                    slots::INVERSE_Y_MAX_METRES,
                ),
            },
            false_easting_metres: p[slots::FALSE_EASTING_METRES],
            false_northing_metres: p[slots::FALSE_NORTHING_METRES],
            satellite_height_metres: p[slots::SATELLITE_HEIGHT_METRES],
            sweep_x,
            ellipsoid_ratio: p[slots::EQUATORIAL_RADIUS_SQUARED] / p[slots::POLAR_RADIUS_SQUARED],
            normalized_c: (-a_over_distance).mul_add(a_over_distance, 1.0),
            minimum_discriminant: p[slots::MINIMUM_UNIT_VECTOR_DISCRIMINANT],
        })
    }

    /// PROJ's geos inverse rejects a ray that misses the ellipsoid, a
    /// negative discriminant; the angle bound and the floor above zero are
    /// cugeo-proj's.
    fn rejection(&self, x: f64, y: f64) -> Option<RowFailure> {
        let limits = Some(RowFailure::OutsideImplementationLimits);
        if !self.rectangle.contains(x, y) {
            return limits;
        }
        let x_angle = (x - self.false_easting_metres) / self.satellite_height_metres;
        let y_angle = (y - self.false_northing_metres) / self.satellite_height_metres;
        let half_pi = std::f64::consts::FRAC_PI_2;
        if x_angle.abs() >= half_pi || y_angle.abs() >= half_pi {
            return limits;
        }
        let (sin_x, cos_x) = x_angle.sin_cos();
        let (sin_y, cos_y) = y_angle.sin_cos();
        let vx = cos_y * cos_x;
        let (vy, vz) = if self.sweep_x {
            (sin_x, cos_x * sin_y)
        } else {
            (cos_y * sin_x, sin_y)
        };
        let ac = (vz * vz).mul_add(self.ellipsoid_ratio, vx.mul_add(vx, vy * vy));
        let vx2 = vx * vx;
        let vx2_error = vx.mul_add(vx, -vx2);
        let ac_c = ac * self.normalized_c;
        let ac_c_error = ac.mul_add(self.normalized_c, -ac_c);
        let high = vx2 - ac_c;
        let low = ((vx2 - high) - ac_c) + vx2_error - ac_c_error;
        let discriminant = high + low;
        if discriminant < 0.0 {
            Some(RowFailure::OutsideOperationDomain)
        } else if discriminant < self.minimum_discriminant {
            limits
        } else {
            None
        }
    }
}

fn normalized_delta_longitude(longitude: f64, central_meridian_radians: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let mut delta = longitude.mul_add(pi / 180.0, -central_meridian_radians);
    if delta > pi || delta < -pi {
        delta = (delta + pi) % std::f64::consts::TAU;
        if delta < 0.0 {
            delta += std::f64::consts::TAU;
        }
        delta -= pi;
    }
    delta
}

/// Decides whether (dx, dy) lies within the closed disk of radius `limit`.
/// Near the circle it corrects the rounded square root with the product and
/// sum residuals, as the device kernels do.
fn physical_radial_domain(dx: f64, dy: f64, limit: f64) -> bool {
    let major = dx.abs().max(dy.abs());
    let minor = dx.abs().min(dy.abs());
    if major.is_nan() || major > limit {
        return false;
    }
    if major == 0.0 {
        return true;
    }
    let sum = major.mul_add(major, minor * minor);
    let limit_squared = limit * limit;
    let ambiguity = 32.0 * f64::EPSILON * limit_squared;
    if sum < limit_squared - ambiguity {
        return true;
    }
    if sum > limit_squared + ambiguity {
        return false;
    }
    let root = sum.sqrt();
    let root_squared = root * root;
    let major_squared = major * major;
    let correction = ((-minor).mul_add(minor, root_squared - major_squared)
        + root.mul_add(root, -root_squared))
        - major.mul_add(major, -major_squared);
    root - correction / (2.0 * root) <= limit
}

fn within_ulps(value: f64, target: f64, ulps: f64) -> bool {
    let scale = value.abs().max(target.abs()).max(1.0);
    (value - target).abs() <= ulps * f64::EPSILON * scale
}

pub(super) fn precise_hypot(first: f64, second: f64) -> f64 {
    let first_square = first * first;
    let second_square = second * second;
    let sum = first_square + second_square;
    if sum == 0.0 {
        return 0.0;
    }
    let partial = sum - first_square;
    let sum_error = (first_square - (sum - partial))
        + (second_square - partial)
        + first.mul_add(first, -first_square)
        + second.mul_add(second, -second_square);
    let root = sum.sqrt();
    root + ((-root).mul_add(root, sum) + sum_error) / (2.0 * root)
}

impl HostDomain {
    /// The cause of a forward geographic input outside the stage's bound:
    /// [`geographic_bound_failure`], and for a general Transverse Mercator
    /// profile PROJ's own rejection too when exact_e_fwd's corrected
    /// normalized easting exceeds its closed limit by more than 1e-12, a
    /// margin within which the arithmetic cannot decide PROJ's outcome. The
    /// CUDA kernel applies the same rule (`outside_box_status`).
    fn forward_bound_failure(&self, longitude: f64, latitude: f64) -> RowFailure {
        let failure = geographic_bound_failure(longitude, latitude);
        match self.geographic {
            GeographicDomain::GeneralTransverseMercator {
                central_meridian_degrees,
                cbg,
                gtu,
                easting_limit,
                ..
            } if failure == RowFailure::OutsideImplementationLimits => {
                let delta = normalize_longitude_delta(longitude, central_meridian_degrees);
                let easting = engsager_easting(cbg, gtu, latitude.to_radians(), delta.to_radians());
                if easting.is_finite() && easting.abs() > easting_limit + 1e-12 {
                    RowFailure::OutsideOperationDomain
                } else {
                    failure
                }
            }
            _ => failure,
        }
    }
}

/// The cause of a forward geographic input outside an implementation bound:
/// the operation domain when PROJ's forward preparation (fwd_prepare) rejects
/// it too, a latitude more than 1e-12 radians beyond a pole or a longitude
/// beyond 10 radians; the implementation limit otherwise. The CUDA kernels
/// classify with the same rule (`cugeo_proj_geographic_bound_status`).
pub(crate) fn geographic_bound_failure(longitude: f64, latitude: f64) -> RowFailure {
    if proj_prepare_rejects(longitude.to_radians(), latitude.to_radians()) {
        RowFailure::OutsideOperationDomain
    } else {
        RowFailure::OutsideImplementationLimits
    }
}

/// Whether PROJ's forward preparation rejects geographic radians.
pub(crate) fn proj_prepare_rejects(longitude: f64, latitude: f64) -> bool {
    latitude.abs() - std::f64::consts::FRAC_PI_2 > 1e-12 || !(-10.0..=10.0).contains(&longitude)
}

#[cfg(test)]
pub(crate) fn host_input_contains(profile: &ProjectionProfile, first: f64, second: f64) -> bool {
    HostDomain::new(profile)
        .expect("lowered profile has a host domain")
        .input_contains(first, second)
}

#[cfg(test)]
mod tests;
