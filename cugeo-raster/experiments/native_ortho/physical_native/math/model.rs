// SPDX-FileCopyrightText: Copyright 2013-2022 CS GROUP
// SPDX-FileCopyrightText: Copyright 2002-2022 CS GROUP
// SPDX-FileCopyrightText: Copyright 2024-2025 CS GROUP
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::interpolation::{self as interp, Pv, Transform};
use super::orientation::{self as orient, EarthOrientation, PoleTable};
use super::rotation as r;
use super::time::{parse_date, tt_jd, utc_offset_of};
use super::*;

#[derive(Clone, Debug)]
struct Samples<T> {
    dates: Vec<Date>,
    seconds: Vec<f64>,
    values: Vec<T>,
    neighbors: usize,
}
impl<T> Samples<T> {
    fn window(&self, date: Date, epoch: i64) -> (usize, Vec<f64>, f64) {
        let first = self.dates[0];
        let last = *self.dates.last().unwrap();
        let clamp = if date.duration_from(first) < 0.0 {
            first
        } else if date.duration_from(last) > 0.0 {
            last
        } else {
            date
        };
        let seconds = clamp.relative_to(epoch);
        let mut index = self.seconds.partition_point(|v| *v <= seconds) as isize - 1;
        for _ in 0..2 {
            let next = (index + 1).min(self.dates.len() as isize - 1) as usize;
            if index + 1 < self.dates.len() as isize && clamp.duration_from(self.dates[next]) >= 0.0
            {
                index += 1;
            }
            if index >= 0 && clamp.duration_from(self.dates[index as usize]) < 0.0 {
                index -= 1;
            }
        }
        let start = (index.max(0) as usize)
            .saturating_sub((self.neighbors - 1) / 2)
            .min(self.dates.len() - self.neighbors);
        let dt = self.dates[start..start + self.neighbors]
            .iter()
            .map(|d| d.duration_from(clamp))
            .collect();
        (start, dt, date.duration_from(clamp))
    }
}
#[derive(Clone, Debug)]
struct Refining {
    center: f64,
    rotation: Option<[Vec<f64>; 3]>,
    homothety: Option<Vec<f64>>,
}
#[derive(Clone, Debug)]
enum LosTransform {
    Rotation {
        axis: Vec3,
        reference: f64,
        coefficients: Vec<f64>,
    },
    ZScale {
        reference: f64,
        coefficients: Vec<f64>,
    },
}
#[derive(Clone, Debug)]
pub struct Sensor {
    raw: Vec<Vec3>,
    transforms: Vec<LosTransform>,
    reference_date: Date,
    reference_line: f64,
    rate: f64,
}
impl Sensor {
    pub fn raw(&self) -> &[Vec3] {
        &self.raw
    }
    pub fn date(&self, line: f64) -> Date {
        self.reference_date
            .shifted_by((line - self.reference_line) / self.rate)
    }
    pub fn matrix(&self, seconds: f64) -> Mat3 {
        let mut combined = r::matrix(r::IDENTITY);
        for transform in &self.transforms {
            let m = match transform {
                LosTransform::Rotation {
                    axis,
                    reference,
                    coefficients,
                } => r::matrix(r::axis_angle(
                    *axis,
                    horner(coefficients, seconds - reference),
                )),
                LosTransform::ZScale {
                    reference,
                    coefficients,
                } => [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, horner(coefficients, seconds - reference)],
                ],
            };
            combined = r::mul(m, combined);
        }
        combined
    }
}
#[derive(Clone, Debug)]
pub struct HostModel {
    datastrip: Datastrip,
    positions: Samples<Vec3>,
    attitudes: Samples<Quat>,
    node_dates: Vec<Date>,
    min_date: Date,
    max_date: Date,
    epoch: i64,
    orientation: EarthOrientation,
    tai_minus_utc: f64,
    pole: PoleTable,
    refining: Option<Refining>,
    pub warnings: Vec<String>,
}
fn unique<T: Clone>(
    dates: Vec<Date>,
    values: Vec<T>,
    kind: &str,
    warnings: &mut Vec<String>,
) -> Result<(Vec<Date>, Vec<T>)> {
    if dates.len() != values.len() {
        return Err(error(
            ErrorKind::InvalidInput,
            format!("{kind} dates and values differ in length"),
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut unique = Vec::new();
    let mut keep = Vec::new();
    for (d, v) in dates.iter().zip(values) {
        if seen.insert((
            d.epoch,
            if d.offset == 0.0 {
                0
            } else {
                d.offset.to_bits()
            },
        )) {
            unique.push(*d);
            keep.push(v);
        }
    }
    if unique.len() != dates.len() {
        warnings.push(format!(
            "Ignoring {} duplicate {kind} dates",
            dates.len() - unique.len()
        ));
    }
    if unique.len() < 2
        || unique
            .windows(2)
            .any(|p| p[1].relative_to(unique[0].epoch) <= p[0].relative_to(unique[0].epoch))
    {
        return Err(error(
            ErrorKind::InvalidInput,
            format!("{kind} dates must be increasing with at least two unique samples"),
        ));
    }
    Ok((unique, keep))
}
impl HostModel {
    /// Own metadata, transform ITRF orbit millimetres to inertial metres and
    /// prepare Earth orientation on the CPU. Reject unsupported leap spans and
    /// spacecraft-position refining, invalid samples and missing attitude times.
    pub fn build(datastrip: Datastrip, use_refining: bool) -> Result<Self> {
        let start = parse_date(&datastrip.sensing_start, TimeScale::Utc)?;
        let stop = parse_date(&datastrip.sensing_stop, TimeScale::Utc)?;
        let epoch = start.epoch;
        let delta = utc_offset_of(&datastrip.sensing_start)?;
        if utc_offset_of(&datastrip.sensing_stop)? != delta {
            return Err(error(
                ErrorKind::UnsupportedMeaning,
                "datastrips spanning a leap second",
            ));
        }
        let mut warnings = Vec::new();
        let b = &datastrip.iers;
        let bulletin_delta = b.gps_minus_utc - b.gps_minus_tai;
        if bulletin_delta.is_finite() && bulletin_delta != delta {
            warnings.push(format!("IERS bulletin TAI-UTC ({bulletin_delta} s) differs from leap-second table ({delta} s)"));
        }
        if ![
            b.ut1_minus_utc,
            b.pole_u_arcsec,
            b.pole_v_arcsec,
            datastrip.line_period_ms,
        ]
        .iter()
        .all(|v| v.is_finite())
            || datastrip.line_period_ms <= 0.0
        {
            return Err(error(
                ErrorKind::InvalidInput,
                "nonfinite Earth orientation or invalid line period",
            ));
        }
        let orientation = EarthOrientation {
            ut1_minus_utc: b.ut1_minus_utc,
            x_pole: b.pole_u_arcsec * orient::ARCSEC,
            y_pole: b.pole_v_arcsec * orient::ARCSEC,
        };
        let dates = datastrip
            .orbit
            .iter()
            .map(|p| parse_date(&p.gps_time, TimeScale::Gps))
            .collect::<Result<Vec<_>>>()?;
        let positions = datastrip
            .orbit
            .iter()
            .map(|p| p.position_mm.map(|v| v as f64 / 1000.0))
            .collect();
        let (pv_dates, pv_positions) = unique(dates, positions, "GPS point", &mut warnings)?;
        let dates = datastrip
            .attitudes
            .iter()
            .map(|q| {
                parse_date(
                    q.gps_time.as_ref().ok_or_else(|| {
                        error(ErrorKind::InvalidInput, "error.quaternion.null.gps")
                    })?,
                    TimeScale::Gps,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let rotations = datastrip.attitudes.iter().map(|q| q.quaternion).collect();
        let (att_dates, rotations) = unique(dates, rotations, "quaternion", &mut warnings)?;
        if rotations.iter().any(|q| {
            !q.iter().all(|v| v.is_finite()) || q.iter().map(|v| v * v).sum::<f64>() == 0.0
        }) {
            return Err(error(
                ErrorKind::InvalidInput,
                "zero or nonfinite attitude quaternion",
            ));
        }
        let seconds = pv_dates
            .iter()
            .chain(&att_dates)
            .map(|d| d.relative_to(epoch))
            .collect::<Vec<_>>();
        let min = seconds.iter().copied().fold(f64::INFINITY, f64::min);
        let max = seconds.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pole = PoleTable::covering(epoch, min - 20.0, max + 20.0);
        let mut eme = Vec::with_capacity(pv_dates.len());
        for (d, p) in pv_dates.iter().zip(pv_positions) {
            let angle = orient::rotation_angle(*d, orientation.ut1_minus_utc - delta);
            eme.push(r::mv(
                orient::itrf_to_eme2000(
                    tt_jd(epoch, d.relative_to(epoch)),
                    orientation,
                    &pole,
                    angle,
                )?,
                p,
            ));
        }
        let rotations = rotations.into_iter().map(r::normalize).collect::<Vec<_>>();
        let mut min_date = pv_dates[0];
        let mut max_date = *pv_dates.last().unwrap();
        let q_first = att_dates[0];
        let q_last = *att_dates.last().unwrap();
        if min_date.duration_from(q_first) < 0.0 && max_date.duration_from(q_first) > 0.0 {
            min_date = q_first;
        }
        if max_date.duration_from(q_last) > 0.0 && min_date.duration_from(q_last) < 0.0 {
            max_date = q_last;
        }
        let count = (max_date.duration_from(min_date) / 0.1).ceil() as usize;
        if count == 0 {
            return Err(error(
                ErrorKind::InvalidInput,
                "empty spacecraft cache span",
            ));
        }
        let mut node_dates = Vec::with_capacity(count);
        let mut node = min_date;
        for _ in 0..count {
            node_dates.push(node);
            node = node.shifted_by(0.1);
        }
        let pv_neighbors = if pv_dates.len() >= 6 { 6 } else { 2 };
        let attitude_neighbors = if att_dates.len() >= 8 { 8 } else { 2 };
        let positions = Samples {
            seconds: pv_dates.iter().map(|d| d.relative_to(epoch)).collect(),
            dates: pv_dates,
            values: eme,
            neighbors: pv_neighbors,
        };
        let attitudes = Samples {
            seconds: att_dates.iter().map(|d| d.relative_to(epoch)).collect(),
            dates: att_dates,
            values: rotations,
            neighbors: attitude_neighbors,
        };
        let center = start
            .shifted_by(stop.duration_from(start) / 2.0)
            .relative_to(epoch);
        let refining = if use_refining {
            refining(&datastrip, center, &mut warnings)?
        } else {
            None
        };
        Ok(Self {
            datastrip,
            positions,
            attitudes,
            node_dates,
            min_date,
            max_date,
            epoch,
            orientation,
            tai_minus_utc: delta,
            pole,
            refining,
            warnings,
        })
    }
    pub fn sensor(&self, gipp: &Gipp, band: &Band, detector: &str) -> Result<Sensor> {
        let lists = gipp
            .viewing
            .get(&band.name)
            .ok_or_else(|| error(ErrorKind::InvalidInput, "missing band viewing directions"))?;
        let wanted = band
            .number
            .parse::<i64>()
            .ok()
            .and_then(|n| self.datastrip.tdi_configuration.get(&n));
        let selected = if band.tdi {
            lists
                .iter()
                .find(|l| Some(&l.tdi_config) == wanted)
                .or_else(|| lists.first())
        } else {
            lists.first()
        }
        .ok_or_else(|| error(ErrorKind::InvalidInput, "empty viewing directions list"))?;
        let (x, y) = selected.detectors.get(detector).ok_or_else(|| {
            error(
                ErrorKind::InvalidInput,
                format!("GIP_VIEDIR for {} has no detector {detector}", band.name),
            )
        })?;
        if x.len() != y.len() || x.len() < 2 || !x.iter().chain(y).all(|v| v.is_finite()) {
            return Err(error(
                ErrorKind::InvalidInput,
                "invalid detector viewing direction arrays",
            ));
        }
        let raw = x
            .iter()
            .zip(y)
            .map(|(x, y)| r::unit([*y, -x, 1.0]))
            .collect();
        let td = gipp
            .focal_plane_to_detector
            .get(&band.focal_plane)
            .and_then(|p| p.get(detector));
        let tf = gipp.msi_to_focal_plane.get(&band.focal_plane);
        let tm = gipp.piloting_to_msi.as_ref();
        let missing = || {
            error(
                ErrorKind::InvalidInput,
                format!(
                    "GIP_SPAMOD lacks {} transforms for detector {detector}",
                    band.focal_plane
                ),
            )
        };
        let (td, tf, tm) = (
            td.ok_or_else(missing)?,
            tf.ok_or_else(missing)?,
            tm.ok_or_else(missing)?,
        );
        let mut transforms = fixed(td, false)?;
        if let Some(refining) = &self.refining {
            transforms.extend(time_dependent(tf, refining, None, None)?);
            transforms.extend(time_dependent(
                tm,
                refining,
                refining.rotation.as_ref(),
                refining.homothety.as_ref(),
            )?);
        } else {
            transforms.extend(fixed(tf, true)?);
            transforms.extend(fixed(tm, true)?);
        }
        let stamps = self
            .datastrip
            .band_time_stamps
            .get(&band.index)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut chosen = None;
        let mut fallback = None;
        for stamp in stamps {
            if stamp.detector == detector {
                chosen = Some(stamp);
            } else {
                fallback = Some(stamp);
            }
        }
        let stamp = chosen.or(fallback).ok_or_else(|| {
            error(
                ErrorKind::InvalidInput,
                format!("datastrip has no time stamp for {}", band.name),
            )
        })?;
        let period = self.datastrip.line_period_ms / 10.0 * band.resolution;
        if !period.is_finite() || period <= 0.0 {
            return Err(error(ErrorKind::InvalidInput, "invalid band line period"));
        }
        let reference_line = if stamp.reference_line == 0 || stamp.reference_line == 1 {
            1.0
        } else {
            stamp.reference_line as f64 * 10.0 / band.resolution
        };
        let reference_date =
            parse_date(&stamp.gps_time, TimeScale::Gps)?.shifted_by((period / 2.0) / 1000.0);
        Ok(Sensor {
            raw,
            transforms,
            reference_date,
            reference_line,
            rate: 1000.0 / period,
        })
    }
    fn check_date(&self, date: Date) -> Result<()> {
        if self.min_date.duration_from(date) > 10.0 || date.duration_from(self.max_date) > 10.0 {
            Err(error(
                ErrorKind::OutOfTimeRange,
                "line dates fall outside ephemeris and attitude span",
            ))
        } else {
            Ok(())
        }
    }
    pub fn check_lines(&self, sensor: &Sensor, lines: &[f64]) -> Result<()> {
        for line in lines {
            if !line.is_finite() {
                return Err(error(ErrorKind::InvalidInput, "nonfinite sensor line"));
            }
            let shift = (*line - sensor.reference_line) / sensor.rate;
            let start = self.min_date.duration_from(sensor.reference_date);
            let stop = self.max_date.duration_from(sensor.reference_date);
            // One second of slack keeps the split-date comparison authoritative
            // while rejecting unrepresentable float shifts before conversion.
            if !shift.is_finite() || shift < start - 11.0 || shift > stop + 11.0 {
                return Err(error(
                    ErrorKind::OutOfTimeRange,
                    "line dates fall outside ephemeris and attitude span",
                ));
            }
            self.check_date(sensor.date(*line))?;
        }
        Ok(())
    }
    fn node(&self, date: Date) -> Result<Date> {
        self.check_date(date)?;
        let k = (date.duration_from(self.node_dates[0]) / 0.1)
            .round_ties_even()
            .max(0.0)
            .min((self.node_dates.len() - 1) as f64) as usize;
        Ok(self.node_dates[k])
    }
    fn node_transform(&self, date: Date) -> Result<Transform> {
        let (start, dt, shift) = self.positions.window(date, self.epoch);
        let [position, velocity, acceleration] =
            interp::derivatives(&dt, &self.positions.values[start..start + dt.len()]);
        let pv = Pv {
            position,
            velocity,
            acceleration,
        }
        .shifted(shift);
        let (start, dt, shift) = self.attitudes.window(date, self.epoch);
        let attitude =
            interp::attitude(&self.attitudes.values[start..start + dt.len()], &dt)?.shifted(shift);
        Ok(interp::spacecraft_to_inertial(pv, attitude))
    }
    /// Timing [reference seconds from model epoch, reference line, seconds per line].
    pub fn line_timing(&self, sensor: &Sensor) -> [f64; 3] {
        [sensor.reference_date.relative_to(self.epoch), sensor.reference_line, 1.0 / sensor.rate]
    }
    /// Geometric ITRS Sun positions in metres at one-based sensor lines.
    pub fn sun_vectors(&self, sensor: &Sensor, lines: &[f64]) -> Result<Vec<Vec3>> {
        self.check_lines(sensor, lines)?;
        lines.iter().map(|&line| self.sun_state(sensor, line).map(|state| state[0])).collect()
    }
    /// ITRS Sun position (m) and first-order velocity (m/s) at one sensor line.
    /// Position uses ERFA epv00 (TT for TDB), c2t06a and embedded IERS data.
    /// Velocity includes orbital motion and nominal spin about ITRS z; the
    /// polar-motion tilt of that axis and slow polar-motion/precession/nutation
    /// rates are omitted over a granule's few seconds.
    pub fn sun_state(&self, sensor: &Sensor, line: f64) -> Result<[Vec3; 2]> {
        #[link(name = "erfa", kind = "static")]
        extern "C" {
            fn eraEpv00(
                a: f64,
                b: f64,
                heliocentric: *mut [Vec3; 2],
                barycentric: *mut [Vec3; 2],
            ) -> i32;
            fn eraC2t06a(
                tta: f64,
                ttb: f64,
                uta: f64,
                utb: f64,
                xp: f64,
                yp: f64,
                rotation: *mut Mat3,
            );
        }
        self.check_lines(sensor, &[line])?;
        let seconds = sensor.date(line).relative_to(self.epoch);
        let (a, b) = tt_jd(self.epoch, seconds);
        let utb =
            b + (self.orientation.ut1_minus_utc - self.tai_minus_utc - 32.184) / 86400.0;
        let mut heliocentric = [[0.0; 3]; 2];
        let mut barycentric = heliocentric;
        let mut rotation = [[0.0; 3]; 3];
        unsafe {
            if eraEpv00(a, b, &mut heliocentric, &mut barycentric) != 0 {
                return Err(error(
                    ErrorKind::UnsupportedMeaning,
                    "ERFA solar ephemeris outside 1900..2100",
                ));
            }
            eraC2t06a(
                a,
                b,
                a,
                utb,
                self.orientation.x_pole,
                self.orientation.y_pole,
                &mut rotation,
            );
        }
        let position = r::mv(rotation, heliocentric[0].map(|v| -v * 149597870700.0));
        let orbital = r::mv(rotation, heliocentric[1].map(|v| -v * 149597870700.0 / 86400.0));
        // ERA advances at 1.00273781191135448 revolutions per UT1 day.
        let omega = 2.0 * std::f64::consts::PI * 1.00273781191135448 / 86400.0;
        let velocity = [orbital[0] + omega * position[1],
                        orbital[1] - omega * position[0], orbital[2]];
        Ok([position, velocity])
    }
    /// Return one ITRF metre position and row-major detector-to-ITRF matrix per
    /// one-based sensor line, in input order. Empty lines return empty rows;
    /// dates beyond the cache span plus 10 seconds fail with OutOfTimeRange.
    pub fn rows(&self, sensor: &Sensor, lines: &[f64]) -> Result<Vec<Row>> {
        self.check_lines(sensor, lines)?;
        let mut cache = std::collections::BTreeMap::new();
        let mut rows = Vec::with_capacity(lines.len());
        for line in lines {
            let date = sensor.date(*line);
            let node = self.node(date)?;
            let key = (node.epoch, node.offset.to_bits());
            let transform = if let Some(t) = cache.get(&key) {
                *t
            } else {
                let t = self.node_transform(node)?;
                cache.insert(key, t);
                t
            };
            let shifted = transform.shifted(date.duration_from(node));
            let position = shifted.position();
            let sc = r::matrix(shifted.angular.rotation);
            let angle =
                orient::rotation_angle(node, self.orientation.ut1_minus_utc - self.tai_minus_utc)
                    + 7.292115146706979e-5 * date.duration_from(node);
            let seconds = date.relative_to(self.epoch);
            let inertial_to_body = r::transpose(orient::itrf_to_eme2000(
                tt_jd(self.epoch, seconds),
                self.orientation,
                &self.pole,
                angle,
            )?);
            let p = r::mv(inertial_to_body, position);
            let c = r::mul(r::mul(inertial_to_body, sc), sensor.matrix(seconds));
            rows.push([
                p[0], p[1], p[2], c[0][0], c[0][1], c[0][2], c[1][0], c[1][1], c[1][2], c[2][0],
                c[2][1], c[2][2],
            ]);
        }
        Ok(rows)
    }
}
fn horner(coefficients: &[f64], x: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |v, c| v * x + c)
}
fn refining(ds: &Datastrip, center: f64, warnings: &mut Vec<String>) -> Result<Option<Refining>> {
    if ds.image_refining_flag.as_ref().map(|s| s.to_uppercase()) != Some("REFINED".into()) {
        return Ok(None);
    }
    let mut rotation: [Option<Vec<f64>>; 3] = [None, None, None];
    let mut homothety = None;
    for correction in &ds.refined_corrections {
        if correction.spacecraft_position.iter().all(Option::is_some) {
            return Err(error(
                ErrorKind::UnsupportedMeaning,
                "Spacecraft_Position refining corrections are not supported",
            ));
        }
        if correction.msi_rotation.iter().any(Option::is_some) {
            rotation = correction.msi_rotation.clone();
        }
        if correction.msi_homothety_z.is_some() {
            homothety = correction.msi_homothety_z.clone();
        }
        if !correction.focal_plane_corrections.is_empty() {
            warnings.push(format!(
                "Focal_Plane_State refining for {} is ignored, as in Sen2VM",
                correction.focal_plane_corrections.join(", ")
            ));
        }
    }
    let rotation = if rotation.iter().all(Option::is_some) {
        Some(rotation.map(Option::unwrap))
    } else {
        None
    };
    Ok(Some(Refining {
        center,
        rotation,
        homothety,
    }))
}
fn axis(axis: Axis) -> Vec3 {
    match axis {
        Axis::X => r::I,
        Axis::Y => r::J,
        Axis::Z => r::K,
    }
}
fn ordered(
    mut rotations: Vec<LosTransform>,
    scale: LosTransform,
    order: CombinationOrder,
) -> Vec<LosTransform> {
    match order {
        CombinationOrder::NoScale => rotations,
        CombinationOrder::ScaleThenRotation => {
            rotations.insert(0, scale);
            rotations
        }
        CombinationOrder::RotationThenScale => {
            rotations.push(scale);
            rotations
        }
    }
}
fn fixed(t: &FrameTransformation, scaled: bool) -> Result<Vec<LosTransform>> {
    let rotations = [&t.r2, &t.r1, &t.r3]
        .into_iter()
        .map(|v| LosTransform::Rotation {
            axis: axis(v.axis),
            reference: 0.0,
            coefficients: vec![-v.value_mrad / 1000.0],
        })
        .collect();
    let order = if scaled {
        t.combination_order
    } else {
        CombinationOrder::NoScale
    };
    Ok(ordered(
        rotations,
        LosTransform::ZScale {
            reference: 0.0,
            coefficients: vec![t.scale_factor],
        },
        order,
    ))
}
fn time_dependent(
    t: &FrameTransformation,
    refining: &Refining,
    polynomials: Option<&[Vec<f64>; 3]>,
    homothety: Option<&Vec<f64>>,
) -> Result<Vec<LosTransform>> {
    let mut rotations = Vec::new();
    for (i, v) in [(1, &t.r2), (0, &t.r1), (2, &t.r3)] {
        let mut coefficients = polynomials
            .map(|p| p[i].clone())
            .unwrap_or_else(|| vec![0.0]);
        if coefficients.is_empty() {
            return Err(error(ErrorKind::InvalidInput, "empty rotation polynomial"));
        }
        coefficients[0] += v.value_mrad / 1000.0;
        rotations.push(LosTransform::Rotation {
            axis: axis(v.axis),
            reference: refining.center,
            coefficients: coefficients.into_iter().map(|v| -v).collect(),
        });
    }
    let mut coefficients = homothety.cloned().unwrap_or_else(|| vec![0.0]);
    if coefficients.is_empty() {
        return Err(error(ErrorKind::InvalidInput, "empty homothety polynomial"));
    }
    coefficients[0] += t.scale_factor;
    Ok(ordered(
        rotations,
        LosTransform::ZScale {
            reference: refining.center,
            coefficients,
        },
        t.combination_order,
    ))
}

#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub west: f64,
    pub south: f64,
    pub east: f64,
    pub north: f64,
}
#[derive(Clone, Copy, Debug)]
pub struct Footprint {
    pub region: Region,
    pub tan_max: f64,
}
fn unpack(row: &Row) -> (Vec3, Mat3) {
    (
        [row[0], row[1], row[2]],
        [
            [row[3], row[4], row[5]],
            [row[6], row[7], row[8]],
            [row[9], row[10], row[11]],
        ],
    )
}
fn direction(raw: &[Vec3], pixel: f64, matrix: Mat3) -> Vec3 {
    let first = pixel.floor().max(0.0).min((raw.len() - 2) as f64) as usize;
    let wb = pixel - first as f64;
    let wa = 1.0 - wb;
    let u = r::mv(matrix, raw[first]);
    let v = r::mv(matrix, raw[first + 1]);
    let un = r::norm(u);
    let vn = r::norm(v);
    let mix = std::array::from_fn(|i| wa * u[i] / un + wb * v[i] / vn);
    let n = r::norm(mix);
    mix.map(|v| v / n)
}
fn valid_ray_inputs(raw: &[Vec3], pixels: &[f64], rows: &[Row]) -> Result<()> {
    if raw.len() < 2
        || pixels.is_empty()
        || rows.is_empty()
        || !raw
            .iter()
            .flatten()
            .chain(pixels)
            .chain(rows.iter().flatten())
            .all(|v| v.is_finite())
    {
        return Err(error(
            ErrorKind::InvalidInput,
            "ray arrays must be nonempty, finite and contain at least two raw pixels",
        ));
    }
    Ok(())
}
/// Unit ITRF directions in row/pixel order. Fractional zero-based pixel centres
/// interpolate normalized adjacent rays; outer coordinates extrapolate the end
/// pair. Empty or nonfinite arrays and fewer than two raw directions fail.
pub fn directions(raw: &[Vec3], pixels: &[f64], rows: &[Row]) -> Result<Vec<Vec3>> {
    valid_ray_inputs(raw, pixels, rows)?;
    Ok(rows
        .iter()
        .flat_map(|row| {
            let (_, matrix) = unpack(row);
            pixels
                .iter()
                .map(move |pixel| direction(raw, *pixel, matrix))
        })
        .collect())
}
/// Boundary-ray extent in degrees over the -500 m and 9000 m offset WGS84
/// ellipsoids, and maximum tangent of view zenith. Rays missing Earth fail.
pub fn footprint(raw: &[Vec3], pixels: &[f64], rows: &[Row]) -> Result<Footprint> {
    valid_ray_inputs(raw, pixels, rows)?;
    let mut region = Region {
        west: f64::INFINITY,
        south: f64::INFINITY,
        east: f64::NEG_INFINITY,
        north: f64::NEG_INFINITY,
    };
    let mut tangent = 0.0_f64;
    for (ri, row) in rows.iter().enumerate() {
        let (origin, matrix) = unpack(row);
        let up = r::unit(origin);
        for (ci, pixel) in pixels.iter().enumerate() {
            if ri != 0 && ri != rows.len() - 1 && ci != 0 && ci != pixels.len() - 1 {
                continue;
            }
            let d = direction(raw, *pixel, matrix);
            let cosine = -r::dot(up, d);
            let t = (1.0 - cosine * cosine).sqrt() / cosine;
            tangent = tangent.max(t);
            for height in [-500.0, 9000.0] {
                let distance = ellipsoid::offset_ellipsoid_entry(origin, d, height);
                let point = r::add(origin, r::scale(d, distance));
                let [lon, lat, _] = ellipsoid::ecef_to_geodetic(point);
                if !lon.is_finite() || !lat.is_finite() {
                    return Err(error(
                        ErrorKind::InvalidInput,
                        "some grid lines of sight do not reach the Earth",
                    ));
                }
                let lon = lon.to_degrees();
                let lat = lat.to_degrees();
                region.west = region.west.min(lon);
                region.east = region.east.max(lon);
                region.south = region.south.min(lat);
                region.north = region.north.max(lat);
            }
        }
    }
    Ok(Footprint {
        region,
        tan_max: tangent,
    })
}
