// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{RpcImageCorrection, RpcModel};
use std::fmt;

mod private {
    pub trait Sealed {}
}

/// A closed ground-to-image sensor model.
///
/// The trait is public so cugeo-raster code can be generic over a sensor model, but
/// it is sealed: downstream crates cannot install callbacks or provide sensor
/// implementations. New, qualified model implementations are exposed through
/// constructors on [`SensorModelHandle`].
pub trait SensorModel: private::Sealed + Send + Sync {
    fn kind(&self) -> SensorKind;

    /// Evaluate a WGS84 longitude/latitude and model-compatible height.
    ///
    /// Successful coordinates use cugeo-raster's pixel-corner convention.
    fn ground_to_pixel(&self, longitude: f64, latitude: f64, height: f64) -> SensorResult;

    fn explain(&self) -> SensorReceipt;
}

/// The qualified sensor implementation owned by a [`SensorModelHandle`].
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum SensorKind {
    Rpc00B,
}

impl SensorKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rpc00B => "rpc00b",
        }
    }
}

/// Result of one ground-to-image sensor evaluation.
///
/// Footprint rejection is intentionally separate from arithmetic failure so
/// geometry receipts can account for the two conditions independently.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
#[non_exhaustive]
pub enum SensorResult {
    Pixel { sample: f64, line: f64 },
    OutsideFootprint,
    NumericalFailure,
}

impl SensorResult {
    pub const fn pixel(self) -> Option<(f64, f64)> {
        match self {
            Self::Pixel { sample, line } => Some((sample, line)),
            Self::OutsideFootprint | Self::NumericalFailure => None,
        }
    }

    pub const fn is_success(self) -> bool {
        matches!(self, Self::Pixel { .. })
    }
}

/// Stable facts about a sensor model that affect geometry interpretation.
///
/// This is deliberately descriptive rather than an execution counter. Per-tile
/// footprint and numerical failure counts belong to the orthorectification
/// execution receipt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct SensorReceipt {
    kind: SensorKind,
    coefficient_count: u32,
    has_explicit_footprint: bool,
}

impl SensorReceipt {
    pub const fn kind(self) -> SensorKind {
        self.kind
    }

    pub const fn coefficient_count(self) -> u32 {
        self.coefficient_count
    }

    /// Whether the model has a declared hard spatial footprint.
    ///
    /// RPC normalization scales alone are not such a footprint: normalized
    /// coordinates outside `[-1, 1]` remain valid evaluation attempts.
    pub const fn has_explicit_footprint(self) -> bool {
        self.has_explicit_footprint
    }
}

#[derive(Clone, Debug, PartialEq)]
enum SensorModelImpl {
    Rpc(RpcModel, RpcImageCorrection),
}

/// An owned, immutable sensor model with no downstream callback surface.
///
/// The private representation keeps the implementation set closed while the
/// public constructors allow new qualified sensor kinds to be added without
/// changing orthorectification APIs.
#[derive(Clone, PartialEq)]
pub struct SensorModelHandle {
    model: SensorModelImpl,
}

impl SensorModelHandle {
    pub(crate) fn rpc_parts(&self) -> (&RpcModel, RpcImageCorrection) {
        match &self.model {
            SensorModelImpl::Rpc(model, correction) => (model, *correction),
        }
    }
    pub fn rpc(model: RpcModel) -> Self {
        Self::corrected_rpc(model, RpcImageCorrection::IDENTITY)
    }

    /// Own a plain polynomial and separate finite image-plane correction.
    /// Singular corrections admit forward geometry; no plain RPC bake occurs.
    pub fn corrected_rpc(model: RpcModel, correction: RpcImageCorrection) -> Self {
        Self {
            model: SensorModelImpl::Rpc(model, correction),
        }
    }

    pub fn rpc_correction(&self) -> RpcImageCorrection {
        match &self.model {
            SensorModelImpl::Rpc(_, correction) => *correction,
        }
    }

    /// Serialize only identity-corrected geometry as plain RPC00B. Nonidentity
    /// executable state refuses capability (2), including affine-only cases.
    pub fn rpc_geotiff_tag(&self) -> crate::Result<&[f64; crate::GEOTIFF_RPC_VALUE_COUNT]> {
        match &self.model {
            SensorModelImpl::Rpc(model, correction) if correction.is_identity() => {
                Ok(model.geotiff_tag())
            }
            _ => Err(crate::Error::Unsupported(
                "missing capability: corrected sensor has no plain RPC00B serialization".into(),
            )),
        }
    }

    pub fn kind(&self) -> SensorKind {
        SensorModel::kind(self)
    }

    pub fn ground_to_pixel(&self, longitude: f64, latitude: f64, height: f64) -> SensorResult {
        SensorModel::ground_to_pixel(self, longitude, latitude, height)
    }

    pub fn explain(&self) -> SensorReceipt {
        SensorModel::explain(self)
    }

    #[cfg(all(feature = "cuda", feature = "orthorect"))]
    pub(crate) fn rpc_model(&self) -> Option<&RpcModel> {
        match &self.model {
            SensorModelImpl::Rpc(model, _) => Some(model),
        }
    }
}

impl fmt::Debug for SensorModelHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SensorModelHandle")
            .field("receipt", &self.explain())
            .finish_non_exhaustive()
    }
}

impl private::Sealed for RpcModel {}

impl SensorModel for RpcModel {
    fn kind(&self) -> SensorKind {
        SensorKind::Rpc00B
    }

    fn ground_to_pixel(&self, longitude: f64, latitude: f64, height: f64) -> SensorResult {
        rpc_evaluate(
            self,
            RpcImageCorrection::IDENTITY,
            longitude,
            latitude,
            height,
        )
    }

    fn explain(&self) -> SensorReceipt {
        SensorReceipt {
            kind: SensorKind::Rpc00B,
            coefficient_count: self.geotiff_tag().len() as u32,
            has_explicit_footprint: self.has_explicit_footprint(),
        }
    }
}

impl private::Sealed for SensorModelHandle {}

impl SensorModel for SensorModelHandle {
    fn kind(&self) -> SensorKind {
        match &self.model {
            SensorModelImpl::Rpc(model, _) => model.kind(),
        }
    }

    fn ground_to_pixel(&self, longitude: f64, latitude: f64, height: f64) -> SensorResult {
        match &self.model {
            SensorModelImpl::Rpc(model, correction) => {
                rpc_evaluate(model, *correction, longitude, latitude, height)
            }
        }
    }

    fn explain(&self) -> SensorReceipt {
        match &self.model {
            SensorModelImpl::Rpc(model, _) => model.explain(),
        }
    }
}

fn rpc_evaluate(
    model: &RpcModel,
    correction: RpcImageCorrection,
    longitude: f64,
    latitude: f64,
    height: f64,
) -> SensorResult {
    if !longitude.is_finite() || !latitude.is_finite() || !height.is_finite() {
        return SensorResult::NumericalFailure;
    }
    if !model.footprint_contains(longitude, latitude) {
        return SensorResult::OutsideFootprint;
    }
    match model.ground_to_pixel_corrected(longitude, latitude, height, correction) {
        Some((sample, line)) => SensorResult::Pixel { sample, line },
        None => SensorResult::NumericalFailure,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GEOTIFF_RPC_VALUE_COUNT;

    fn identity_rpc() -> RpcModel {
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
        values[14] = 1.0;
        values[32] = 1.0;
        values[53] = 1.0;
        values[72] = 1.0;
        RpcModel::from_geotiff_tag(&values).unwrap()
    }

    #[test]
    fn rpc_handle_preserves_pixel_corner_coordinates() {
        let sensor = SensorModelHandle::rpc(identity_rpc());
        assert_eq!(sensor.kind(), SensorKind::Rpc00B);
        let SensorResult::Pixel { sample, line } = sensor.ground_to_pixel(10.05, 20.1, 350.0)
        else {
            panic!("RPC evaluation unexpectedly failed");
        };
        assert!((sample - 100.5).abs() < 1e-10);
        assert!((line - 140.5).abs() < 1e-10);
    }

    #[test]
    fn malformed_evaluation_is_numerical_not_footprint_failure() {
        let sensor = SensorModelHandle::rpc(identity_rpc());
        assert_eq!(
            sensor.ground_to_pixel(f64::NAN, 20.0, 100.0),
            SensorResult::NumericalFailure
        );

        // Longitude is beyond the RPC normalization interval, but that interval
        // is diagnostic and not an implicitly declared spatial footprint.
        assert!(sensor.ground_to_pixel(10.2, 20.0, 100.0).is_success());
    }

    #[test]
    fn receipt_describes_rpc_without_claiming_a_footprint() {
        let receipt = SensorModelHandle::rpc(identity_rpc()).explain();
        assert_eq!(receipt.kind(), SensorKind::Rpc00B);
        assert_eq!(receipt.kind().name(), "rpc00b");
        assert_eq!(receipt.coefficient_count(), 92);
        assert!(!receipt.has_explicit_footprint());
    }

    #[test]
    fn explicit_rpc_footprint_is_reported_and_distinct_from_arithmetic_failure() {
        let model =
            identity_rpc().with_footprint(crate::RpcFootprint::new(9.9, 19.9, 10.1, 20.1).unwrap());
        let sensor = SensorModelHandle::rpc(model);
        assert!(sensor.explain().has_explicit_footprint());
        assert_eq!(
            sensor.ground_to_pixel(10.2, 20.0, 100.0),
            SensorResult::OutsideFootprint
        );
        assert_eq!(
            sensor.ground_to_pixel(f64::NAN, 20.0, 100.0),
            SensorResult::NumericalFailure
        );
    }
}
