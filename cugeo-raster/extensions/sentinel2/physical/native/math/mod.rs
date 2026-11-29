// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native Sentinel-2 host geometry. Time uses split TAI seconds from J2000;
//! positions are metres in ITRF, rotations are row-major, and angles are radians.

pub mod interpolation;
mod model;
pub mod orientation;
pub mod rotation;
pub mod time;
use crate::memory::Map as BTreeMap;
pub use crate::memory::{Buffer as Vec, Text as String};
pub use model::HostModel;
pub use time::{Date, TimeScale};

pub type Vec3 = [f64; 3];
pub type Quat = [f64; 4];
pub type Mat3 = [[f64; 3]; 3];
pub type Row = [f64; 12];
pub type Result<T> = std::result::Result<T, MathError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    InvalidInput,
    UnsupportedMeaning,
    OutOfTimeRange,
    Arithmetic,
}
#[derive(Debug, Clone)]
pub struct MathError {
    pub kind: ErrorKind,
    pub detail: std::string::String,
}
impl std::fmt::Display for MathError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.detail)
    }
}
impl std::error::Error for MathError {}
pub(crate) fn error(kind: ErrorKind, detail: impl Into<std::string::String>) -> MathError {
    MathError {
        kind,
        detail: detail.into(),
    }
}

#[derive(Clone, Debug)]
pub struct Iers {
    pub ut1_minus_utc: f64,
    pub gps_minus_utc: f64,
    pub gps_minus_tai: f64,
    pub pole_u_arcsec: f64,
    pub pole_v_arcsec: f64,
}
#[derive(Clone, Debug)]
pub struct OrbitSample {
    pub gps_time: String,
    pub position_mm: [i64; 3],
    pub velocity_mm_s: Vec3,
}
#[derive(Clone, Debug)]
pub struct AttitudeSample {
    pub gps_time: Option<String>,
    pub quaternion: Quat,
}
#[derive(Clone, Debug)]
pub struct TimeStamp {
    pub detector: String,
    pub reference_line: i64,
    pub gps_time: String,
}
#[derive(Clone, Debug)]
pub struct RefinedCorrection {
    pub spacecraft_position: Option<[Option<Vec<f64>>; 3]>,
    pub msi_rotation: [Option<Vec<f64>>; 3],
    pub msi_homothety_z: Option<Vec<f64>>,
    pub focal_plane_corrections: Vec<String>,
}
#[derive(Clone, Debug)]
pub struct Datastrip {
    pub sensing_start: String,
    pub sensing_stop: String,
    pub line_period_ms: f64,
    pub band_time_stamps: BTreeMap<i64, Vec<TimeStamp>>,
    pub tdi_configuration: BTreeMap<i64, String>,
    pub image_refining_flag: Option<String>,
    pub refined_corrections: Vec<RefinedCorrection>,
    pub orbit: Vec<OrbitSample>,
    pub attitudes: Vec<AttitudeSample>,
    pub iers: Iers,
}
#[derive(Clone, Copy, Debug)]
pub enum Axis {
    X,
    Y,
    Z,
}
#[derive(Clone, Debug)]
pub struct AxisRotation {
    pub axis: Axis,
    pub value_mrad: f64,
}
#[derive(Clone, Copy, Debug)]
pub enum CombinationOrder {
    NoScale,
    ScaleThenRotation,
    RotationThenScale,
}
#[derive(Clone, Debug)]
pub struct FrameTransformation {
    pub r1: AxisRotation,
    pub r2: AxisRotation,
    pub r3: AxisRotation,
    pub scale_factor: f64,
    pub combination_order: CombinationOrder,
}
#[derive(Clone, Debug)]
pub struct ViewingList {
    pub tdi_config: String,
    pub detectors: BTreeMap<String, (Vec<f64>, Vec<f64>)>,
}
#[derive(Clone, Debug)]
pub struct Gipp {
    pub viewing: BTreeMap<String, Vec<ViewingList>>,
    pub piloting_to_msi: Option<FrameTransformation>,
    pub msi_to_focal_plane: BTreeMap<String, FrameTransformation>,
    pub focal_plane_to_detector: BTreeMap<String, BTreeMap<String, FrameTransformation>>,
}
#[derive(Clone, Debug)]
pub struct Band {
    pub name: String,
    pub index: i64,
    pub number: String,
    pub resolution: f64,
    pub focal_plane: String,
    pub tdi: bool,
}
