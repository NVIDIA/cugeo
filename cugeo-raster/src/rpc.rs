// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Result};

pub const GEOTIFF_RPC_VALUE_COUNT: usize = 92;

const LINE_NUMERATOR_START: usize = 12;
const LINE_DENOMINATOR_START: usize = 32;
const SAMPLE_NUMERATOR_START: usize = 52;
const SAMPLE_DENOMINATOR_START: usize = 72;
const COEFFICIENT_COUNT: usize = 20;

/// Inclusive longitude/latitude bounds for an RPC model's validity footprint.
///
/// The bounds use WGS84 longitude/latitude axis order. They are an explicit
/// validity declaration, not the RPC normalization interval: normalized
/// coordinates outside `[-1, 1]` remain valid evaluation attempts when no
/// footprint is attached.
///
/// A footprint with `west > east` crosses the antimeridian and contains
/// longitudes on either side of ±180 degrees. Equal west/east bounds are
/// rejected as empty rather than interpreted as the whole globe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RpcFootprint {
    west: f64,
    south: f64,
    east: f64,
    north: f64,
}

impl RpcFootprint {
    /// Construct finite, non-empty bounds in longitude/latitude axis order.
    pub fn new(west: f64, south: f64, east: f64, north: f64) -> Result<Self> {
        for (name, value) in [
            ("west", west),
            ("south", south),
            ("east", east),
            ("north", north),
        ] {
            if !value.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "RPC footprint {name} must be finite"
                )));
            }
        }
        if west == east {
            return Err(Error::InvalidArgument(
                "RPC footprint west and east must differ".into(),
            ));
        }
        if south >= north {
            return Err(Error::InvalidArgument(
                "RPC footprint south must be less than north".into(),
            ));
        }
        Ok(Self {
            west,
            south,
            east,
            north,
        })
    }

    pub const fn west(&self) -> f64 {
        self.west
    }

    pub const fn south(&self) -> f64 {
        self.south
    }

    pub const fn east(&self) -> f64 {
        self.east
    }

    pub const fn north(&self) -> f64 {
        self.north
    }

    pub const fn crosses_antimeridian(&self) -> bool {
        self.west > self.east
    }

    /// Whether a finite longitude/latitude lies on or inside the bounds.
    pub fn contains(&self, longitude: f64, latitude: f64) -> bool {
        let longitude_inside = if self.crosses_antimeridian() {
            longitude >= self.west || longitude <= self.east
        } else {
            longitude >= self.west && longitude <= self.east
        };
        longitude.is_finite()
            && latitude.is_finite()
            && longitude_inside
            && latitude >= self.south
            && latitude <= self.north
    }
}

/// A validated RPC00B ground-to-image rational polynomial model.
///
/// Longitude and latitude are degrees and height is in the vertical units
/// declared by the source product (normally ellipsoidal metres). Returned
/// sample/line coordinates use cugeo-raster's pixel-corner convention, where the
/// upper-left pixel centre is (0.5, 0.5).
#[derive(Clone, Debug, PartialEq)]
pub struct RpcModel {
    values: [f64; GEOTIFF_RPC_VALUE_COUNT],
    footprint: Option<RpcFootprint>,
}

pub(crate) struct RpcPixels {
    pub raw: (f64, f64),
    pub centers: (f64, f64),
    pub corrected: (f64, f64),
}

impl RpcModel {
    /// Construct a model from GeoTIFF RPCCoefficientTag (50844) values.
    ///
    /// GeoTIFF stores ERR_BIAS and ERR_RAND as `-1` when unknown. Otherwise
    /// they must be non-negative. The five normalization scales must be
    /// positive. Offsets and coefficients are required to be finite, but are
    /// not restricted to nominal image, Earth, coefficient, or normalized
    /// coordinate ranges: valid RPC products can require extrapolation.
    pub fn from_geotiff_tag(values: &[f64]) -> Result<Self> {
        let values = *crate::RpcMetadata::from_geotiff_tag(values)?
            .geotiff_tag()
            .expect("tag RPC");
        for (name, index) in [("ERR_BIAS", 0usize), ("ERR_RAND", 1)] {
            if values[index] < 0.0 && values[index] != -1.0 {
                return Err(Error::InvalidArgument(format!(
                    "GeoTIFF RPC {name} must be -1 when unknown or non-negative"
                )));
            }
        }
        for (name, index) in [
            ("LINE_SCALE", 7usize),
            ("SAMP_SCALE", 8),
            ("LAT_SCALE", 9),
            ("LONG_SCALE", 10),
            ("HEIGHT_SCALE", 11),
        ] {
            if values[index] <= 0.0 {
                return Err(Error::InvalidArgument(format!(
                    "GeoTIFF RPC {name} must be positive"
                )));
            }
        }
        for (name, start) in [
            ("LINE_DEN_COEFF", LINE_DENOMINATOR_START),
            ("SAMP_DEN_COEFF", SAMPLE_DENOMINATOR_START),
        ] {
            if values[start..start + COEFFICIENT_COUNT]
                .iter()
                .all(|coefficient| *coefficient == 0.0)
            {
                return Err(Error::InvalidArgument(format!(
                    "GeoTIFF RPC {name} must not be the zero polynomial"
                )));
            }
        }
        Ok(Self {
            values,
            footprint: None,
        })
    }

    /// Attach an explicit hard validity footprint to this model.
    ///
    /// Evaluation on the inclusive boundary succeeds. Evaluation outside the
    /// bounds returns `None`. The footprint does not alter the 92 GeoTIFF tag
    /// values and is not inferred when constructing from that tag.
    pub fn with_footprint(mut self, footprint: RpcFootprint) -> Self {
        self.footprint = Some(footprint);
        self
    }

    /// Return the explicit hard validity footprint, if one was attached.
    pub const fn explicit_footprint(&self) -> Option<&RpcFootprint> {
        self.footprint.as_ref()
    }

    /// Whether this model has an explicit hard validity footprint.
    pub const fn has_explicit_footprint(&self) -> bool {
        self.footprint.is_some()
    }

    /// Test the model's explicit footprint.
    ///
    /// A model without a footprint returns `true` for all finite coordinates;
    /// it does not turn the nominal RPC normalization interval into a spatial
    /// validity guard. Non-finite coordinates always return `false`.
    pub fn footprint_contains(&self, longitude: f64, latitude: f64) -> bool {
        if !longitude.is_finite() || !latitude.is_finite() {
            return false;
        }
        self.footprint
            .as_ref()
            .is_none_or(|footprint| footprint.contains(longitude, latitude))
    }

    pub fn geotiff_tag(&self) -> &[f64; GEOTIFF_RPC_VALUE_COUNT] {
        &self.values
    }

    /// Evaluate longitude/latitude/height to source sample/line.
    ///
    /// `None` reports a non-finite input, explicit footprint rejection, a zero
    /// or non-finite rational denominator, or a non-finite output. Normalized
    /// coordinates outside the nominal `[-1, 1]` model domain are not rejected.
    /// Longitude normalization performs one `360` degree unwrap when the
    /// difference from LONG_OFF exceeds `270` degrees, resolving equivalent
    /// representations immediately across the antimeridian while preserving
    /// ordinary extrapolation.
    pub fn ground_to_pixel(
        &self,
        longitude: f64,
        latitude: f64,
        height: f64,
    ) -> Option<(f64, f64)> {
        self.ground_to_pixel_corrected(
            longitude,
            latitude,
            height,
            crate::RpcImageCorrection::IDENTITY,
        )
    }

    /// Evaluate with a native image-plane correction before corner conversion.
    /// Failure and units follow `ground_to_pixel`; no serialization is implied.
    pub fn ground_to_pixel_corrected(
        &self,
        longitude: f64,
        latitude: f64,
        height: f64,
        correction: crate::RpcImageCorrection,
    ) -> Option<(f64, f64)> {
        self.evaluate_pixels(longitude, latitude, height, correction)
            .map(|pixels| pixels.corrected)
    }

    /// Both corner-coordinate forms from one unrounded center evaluation.
    /// Corrected residuals cannot reconstruct a small, amplified center offset
    /// from a rounded raw corner coordinate.
    pub(crate) fn evaluate_pixels(
        &self,
        longitude: f64,
        latitude: f64,
        height: f64,
        correction: crate::RpcImageCorrection,
    ) -> Option<RpcPixels> {
        if !height.is_finite() || !self.footprint_contains(longitude, latitude) {
            return None;
        }
        let longitude = longitude_delta(longitude, self.values[5]) / self.values[10];
        let latitude = (latitude - self.values[4]) / self.values[9];
        let height = (height - self.values[6]) / self.values[11];
        let terms = rpc00b_terms(longitude, latitude, height);
        let line_denominator = dot(
            &terms,
            coefficient_array(
                &self.values[LINE_DENOMINATOR_START..LINE_DENOMINATOR_START + COEFFICIENT_COUNT],
            ),
        );
        let sample_denominator = dot(
            &terms,
            coefficient_array(
                &self.values
                    [SAMPLE_DENOMINATOR_START..SAMPLE_DENOMINATOR_START + COEFFICIENT_COUNT],
            ),
        );
        if line_denominator == 0.0
            || sample_denominator == 0.0
            || !line_denominator.is_finite()
            || !sample_denominator.is_finite()
        {
            return None;
        }
        let line = dot(
            &terms,
            coefficient_array(
                &self.values[LINE_NUMERATOR_START..LINE_NUMERATOR_START + COEFFICIENT_COUNT],
            ),
        ) / line_denominator;
        let sample = dot(
            &terms,
            coefficient_array(
                &self.values[SAMPLE_NUMERATOR_START..SAMPLE_NUMERATOR_START + COEFFICIENT_COUNT],
            ),
        ) / sample_denominator;
        let sample = sample * self.values[8] + self.values[3];
        let line = line * self.values[7] + self.values[2];
        let centers = (sample, line);
        let raw = (sample + 0.5, line + 0.5);
        let (line, sample) = correction.apply(line, sample)?;
        let (sample, line) = (sample + 0.5, line + 0.5);
        (sample.is_finite() && line.is_finite()).then_some(RpcPixels {
            raw,
            centers,
            corrected: (sample, line),
        })
    }
}

/// Difference two longitude representations while preserving ordinary RPC
/// extrapolation. The one-step unwrap only resolves the opposite-sign
/// representations immediately around the antimeridian.
pub(crate) fn longitude_delta(longitude: f64, longitude_offset: f64) -> f64 {
    let difference = longitude - longitude_offset;
    if difference < -270.0 {
        difference + 360.0
    } else if difference > 270.0 {
        difference - 360.0
    } else {
        difference
    }
}

fn coefficient_array(values: &[f64]) -> &[f64; COEFFICIENT_COUNT] {
    values
        .try_into()
        .expect("RPC coefficient slice has 20 values")
}

fn dot(terms: &[f64; COEFFICIENT_COUNT], coefficients: &[f64; COEFFICIENT_COUNT]) -> f64 {
    terms
        .iter()
        .zip(coefficients)
        .map(|(term, coefficient)| term * coefficient)
        .sum()
}

/// Compute the RPC00B terms in the order specified by the GeoTIFF RPC tag.
fn rpc00b_terms(longitude: f64, latitude: f64, height: f64) -> [f64; COEFFICIENT_COUNT] {
    let longitude2 = longitude * longitude;
    let latitude2 = latitude * latitude;
    let height2 = height * height;
    [
        1.0,
        longitude,
        latitude,
        height,
        longitude * latitude,
        longitude * height,
        latitude * height,
        longitude2,
        latitude2,
        height2,
        longitude * latitude * height,
        longitude2 * longitude,
        longitude * latitude2,
        longitude * height2,
        longitude2 * latitude,
        latitude2 * latitude,
        latitude * height2,
        longitude2 * height,
        latitude2 * height,
        height2 * height,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_values() -> [f64; GEOTIFF_RPC_VALUE_COUNT] {
        let mut values = [0.0; GEOTIFF_RPC_VALUE_COUNT];
        values[2] = 40.0;
        values[3] = 50.0;
        values[4] = 20.0;
        values[5] = 10.0;
        values[6] = 100.0;
        values[7] = 200.0;
        values[8] = 100.0;
        values[9] = 0.2;
        values[10] = 0.1;
        values[11] = 500.0;
        values[14] = 1.0; // line numerator P
        values[32] = 1.0; // line denominator 1
        values[53] = 1.0; // sample numerator L
        values[72] = 1.0; // sample denominator 1
        values
    }

    fn identity_model() -> RpcModel {
        RpcModel::from_geotiff_tag(&identity_values()).unwrap()
    }

    fn unit_values() -> [f64; GEOTIFF_RPC_VALUE_COUNT] {
        let mut values = [0.0; GEOTIFF_RPC_VALUE_COUNT];
        values[7..12].fill(1.0);
        values[LINE_DENOMINATOR_START] = 1.0;
        values[SAMPLE_DENOMINATOR_START] = 1.0;
        values
    }

    #[test]
    fn evaluates_rpc00b_and_converts_pixel_centres_to_corners() {
        let model = identity_model();
        let (sample, line) = model.ground_to_pixel(10.05, 20.1, 350.0).unwrap();
        assert!((sample - 100.5).abs() < 1e-10);
        assert!((line - 140.5).abs() < 1e-10);

        // RPC line/sample offsets refer to pixel centres. Even the model
        // origin must therefore be shifted to cugeo-raster's corner coordinates.
        let (sample, line) = model.ground_to_pixel(10.0, 20.0, 100.0).unwrap();
        assert_eq!((sample, line), (50.5, 40.5));
    }

    #[test]
    fn uses_every_rpc00b_term_in_the_specified_order() {
        // L=2, P=3, H=5 gives every term a distinct, exactly representable
        // value. Coordinates outside the normalized interval are intentional:
        // that interval is not an implicit footprint.
        let expected_terms = [
            1.0, 2.0, 3.0, 5.0, 6.0, 10.0, 15.0, 4.0, 9.0, 25.0, 30.0, 8.0, 18.0, 50.0, 12.0, 27.0,
            75.0, 20.0, 45.0, 125.0,
        ];
        assert_eq!(rpc00b_terms(2.0, 3.0, 5.0), expected_terms);

        for (term_index, expected) in expected_terms.into_iter().enumerate() {
            let mut values = unit_values();
            values[LINE_NUMERATOR_START + term_index] = 1.0;
            values[SAMPLE_NUMERATOR_START + term_index] = 1.0;
            let (sample, line) = RpcModel::from_geotiff_tag(&values)
                .unwrap()
                .ground_to_pixel(2.0, 3.0, 5.0)
                .unwrap();
            assert_eq!(
                (sample, line),
                (expected + 0.5, expected + 0.5),
                "RPC00B numerator term {term_index}"
            );
        }
    }

    #[test]
    fn evaluates_height_and_cubic_terms_analytically() {
        let mut values = unit_values();
        values[LINE_NUMERATOR_START + 3] = 2.0; // 2H
        values[LINE_NUMERATOR_START + 19] = -0.25; // -H^3/4
        values[SAMPLE_NUMERATOR_START + 5] = 3.0; // 3LH
        values[SAMPLE_NUMERATOR_START + 16] = 0.5; // PH^2/2
        let model = RpcModel::from_geotiff_tag(&values).unwrap();
        let (sample, line) = model.ground_to_pixel(2.0, 3.0, 4.0).unwrap();
        assert_eq!(line, -7.5); // 2*4 - 4^3/4 + centre shift
        assert_eq!(sample, 48.5); // 3*2*4 + 3*4^2/2 + centre shift
    }

    #[test]
    fn unwraps_longitude_once_at_the_antimeridian_without_clamping_extrapolation() {
        let mut values = unit_values();
        values[SAMPLE_NUMERATOR_START + 1] = 1.0; // L
        values[5] = -179.0;
        let model = RpcModel::from_geotiff_tag(&values).unwrap();
        assert_eq!(model.ground_to_pixel(179.0, 0.0, 0.0).unwrap().0, -1.5);

        values[5] = 179.0;
        let model = RpcModel::from_geotiff_tag(&values).unwrap();
        assert_eq!(model.ground_to_pixel(-179.0, 0.0, 0.0).unwrap().0, 2.5);

        values[5] = 0.0;
        let model = RpcModel::from_geotiff_tag(&values).unwrap();
        assert_eq!(model.ground_to_pixel(200.0, 0.0, 0.0).unwrap().0, 200.5);
        assert_eq!(model.ground_to_pixel(270.0, 0.0, 0.0).unwrap().0, 270.5);
    }

    #[test]
    fn applies_line_and_sample_denominators_to_the_correct_axes() {
        let mut values = unit_values();
        values[LINE_NUMERATOR_START] = 1.0;
        values[SAMPLE_NUMERATOR_START] = 1.0;
        values[LINE_DENOMINATOR_START] = 0.0;
        values[LINE_DENOMINATOR_START + 3] = 1.0; // H
        values[SAMPLE_DENOMINATOR_START] = 0.0;
        values[SAMPLE_DENOMINATOR_START + 1] = 1.0; // L
        let (sample, line) = RpcModel::from_geotiff_tag(&values)
            .unwrap()
            .ground_to_pixel(2.0, 3.0, 5.0)
            .unwrap();
        assert_eq!(sample, 1.0); // 1/L + centre shift
        assert_eq!(line, 0.7); // 1/H + centre shift
    }

    #[test]
    fn rejects_wrong_value_count_and_every_non_finite_tag_position() {
        assert!(RpcModel::from_geotiff_tag(&[0.0; 91]).is_err());
        assert!(RpcModel::from_geotiff_tag(&[0.0; 93]).is_err());

        for invalid_value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for index in 0..GEOTIFF_RPC_VALUE_COUNT {
                let mut values = identity_values();
                values[index] = invalid_value;
                assert!(
                    RpcModel::from_geotiff_tag(&values).is_err(),
                    "accepted {invalid_value:?} at GeoTIFF RPC index {index}"
                );
            }
        }
    }

    #[test]
    fn validates_error_estimates_scales_and_denominator_polynomials() {
        let mut values = identity_values();
        values[0] = -1.0;
        values[1] = -1.0;
        RpcModel::from_geotiff_tag(&values).unwrap();
        for index in [0usize, 1] {
            let mut values = identity_values();
            values[index] = -0.5;
            assert!(RpcModel::from_geotiff_tag(&values).is_err());
        }

        for index in 7..12 {
            for invalid_scale in [0.0, -0.0, -1.0] {
                let mut values = identity_values();
                values[index] = invalid_scale;
                assert!(
                    RpcModel::from_geotiff_tag(&values).is_err(),
                    "accepted scale {invalid_scale:?} at index {index}"
                );
            }
        }

        let mut values = identity_values();
        values[LINE_DENOMINATOR_START..LINE_DENOMINATOR_START + COEFFICIENT_COUNT].fill(0.0);
        assert!(RpcModel::from_geotiff_tag(&values).is_err());
        let mut values = identity_values();
        values[SAMPLE_DENOMINATOR_START..SAMPLE_DENOMINATOR_START + COEFFICIENT_COUNT].fill(-0.0);
        assert!(RpcModel::from_geotiff_tag(&values).is_err());
    }

    #[test]
    fn rejects_zero_or_non_finite_denominators_and_outputs() {
        let mut values = identity_values();
        values[LINE_DENOMINATOR_START] = 0.0;
        values[LINE_DENOMINATOR_START + 1] = 1.0; // denominator L
        let model = RpcModel::from_geotiff_tag(&values).unwrap();
        assert_eq!(model.ground_to_pixel(10.0, 20.0, 100.0), None);

        let mut values = identity_values();
        values[SAMPLE_DENOMINATOR_START] = 0.0;
        values[SAMPLE_DENOMINATOR_START + 3] = 1.0; // denominator H
        let model = RpcModel::from_geotiff_tag(&values).unwrap();
        assert_eq!(model.ground_to_pixel(10.0, 20.0, 100.0), None);

        // Finite inputs can still overflow normalization/cubic evaluation.
        assert_eq!(
            identity_model().ground_to_pixel(f64::MAX, 20.0, 100.0),
            None
        );

        let mut values = unit_values();
        values[SAMPLE_NUMERATOR_START] = 2.0;
        values[8] = f64::MAX;
        let model = RpcModel::from_geotiff_tag(&values).unwrap();
        assert_eq!(model.ground_to_pixel(0.0, 0.0, 0.0), None);
    }

    #[test]
    fn rejects_non_finite_evaluation_inputs() {
        let model = identity_model();
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(model.ground_to_pixel(value, 20.0, 100.0), None);
            assert_eq!(model.ground_to_pixel(10.0, value, 100.0), None);
            assert_eq!(model.ground_to_pixel(10.0, 20.0, value), None);
        }
    }

    #[test]
    fn explicit_footprint_is_validated_inclusive_and_not_inferred() {
        let model = identity_model();
        assert!(!model.has_explicit_footprint());
        assert!(model.footprint_contains(1000.0, -1000.0));

        let footprint = RpcFootprint::new(9.9, 19.8, 10.1, 20.2).unwrap();
        assert_eq!(footprint.west(), 9.9);
        assert_eq!(footprint.south(), 19.8);
        assert_eq!(footprint.east(), 10.1);
        assert_eq!(footprint.north(), 20.2);
        for (longitude, latitude) in [
            (9.9, 19.8),
            (9.9, 20.2),
            (10.1, 19.8),
            (10.1, 20.2),
            (10.0, 20.0),
        ] {
            assert!(footprint.contains(longitude, latitude));
        }
        assert!(!footprint.contains(9.8, 20.0));
        assert!(!footprint.contains(10.0, 20.3));
        assert!(!footprint.contains(f64::NAN, 20.0));

        let model = model.with_footprint(footprint);
        assert!(model.has_explicit_footprint());
        assert_eq!(model.explicit_footprint(), Some(&footprint));
        assert!(model.ground_to_pixel(9.9, 19.8, 100.0).is_some());
        assert_eq!(model.ground_to_pixel(9.8, 20.0, 100.0), None);
    }

    #[test]
    fn explicit_footprint_can_cross_the_antimeridian() {
        let footprint = RpcFootprint::new(179.0, -10.0, -178.0, 10.0).unwrap();
        assert!(footprint.crosses_antimeridian());
        for longitude in [179.0, 179.5, 180.0, -180.0, -179.0, -178.0] {
            assert!(footprint.contains(longitude, 0.0), "{longitude}");
        }
        for longitude in [178.999, -177.999, 0.0] {
            assert!(!footprint.contains(longitude, 0.0), "{longitude}");
        }
        assert!(!footprint.contains(179.5, 10.001));
    }

    #[test]
    fn rejects_malformed_footprint_bounds() {
        for bounds in [
            (f64::NAN, 0.0, 1.0, 1.0),
            (0.0, f64::INFINITY, 1.0, 1.0),
            (0.0, 0.0, f64::NEG_INFINITY, 1.0),
            (0.0, 0.0, 1.0, f64::NAN),
            (1.0, 0.0, 1.0, 1.0),
            (0.0, 1.0, 1.0, 1.0),
            (0.0, 2.0, 1.0, 1.0),
        ] {
            assert!(RpcFootprint::new(bounds.0, bounds.1, bounds.2, bounds.3).is_err());
        }
    }
}
