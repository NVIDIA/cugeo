// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    math::*,
    metadata::{Document, Field},
    Error, Result,
};
use std::{collections::BTreeMap, path::Path};

pub fn read(path: &Path, kind: u32) -> Result<Document> {
    let _range = super::nvtx::Range::new(c"physical.metadata");
    Document::parse(
        &std::fs::read(path).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))?,
        kind,
    )
}
fn text(f: Field<'_>, key: &str) -> Result<String> {
    Ok(f.get(key)?.text()?.to_owned())
}
fn polynomial(f: Field<'_>) -> Result<Option<Vec<f64>>> {
    Ok(if f.absent() {
        None
    } else {
        Some(f.reals()?.to_vec())
    })
}
fn xyz(f: Field<'_>) -> Result<[Option<Vec<f64>>; 3]> {
    f.list()?
        .into_iter()
        .map(polynomial)
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| Error::invalid("three polynomial axes required"))
}
pub fn datastrip(root: Field<'_>) -> Result<Datastrip> {
    let iers = root.get("iers")?;
    let mut stamps = BTreeMap::new();
    for b in root.get("band_time_stamps")?.list()? {
        let values = b
            .get("detectors")?
            .list()?
            .into_iter()
            .map(|d| {
                Ok(TimeStamp {
                    detector: text(d, "detector")?,
                    reference_line: d.get("reference_line")?.integer()?,
                    gps_time: text(d, "gps_time")?,
                })
            })
            .collect::<Result<_>>()?;
        stamps.insert(b.get("band")?.integer()?, values);
    }
    let mut tdi_configuration = BTreeMap::new();
    for b in root.get("tdi_configuration")?.list()? {
        tdi_configuration.insert(b.get("band")?.integer()?, text(b, "value")?);
    }
    let corrections = root
        .get("refined_corrections")?
        .list()?
        .into_iter()
        .map(|r| {
            Ok(RefinedCorrection {
                spacecraft_position: xyz(r.get("spacecraft_position")?)?,
                msi_rotation: xyz(r.get("msi_rotation")?)?,
                msi_homothety_z: polynomial(r.get("msi_homothety_z")?)?,
                focal_plane_corrections: r
                    .get("focal_plane_corrections")?
                    .list()?
                    .into_iter()
                    .map(|s| Ok(s.text()?.to_owned()))
                    .collect::<Result<_>>()?,
            })
        })
        .collect::<Result<_>>()?;
    let dates = root.get("gps_times")?.list()?;
    let positions = root.get("gps_positions_mm")?.integers()?;
    if positions.len()
        != dates
            .len()
            .checked_mul(3)
            .ok_or_else(|| Error::invalid("orbit extent overflow"))?
    {
        return Err(Error::invalid("orbit shape"));
    }
    let orbit = dates
        .into_iter()
        .zip(positions.chunks_exact(3))
        .map(|(d, p)| {
            Ok(OrbitSample {
                gps_time: d.text()?.into(),
                position_mm: p.try_into().unwrap(),
            })
        })
        .collect::<Result<_>>()?;
    let dates = root.get("attitude_times")?.list()?;
    let quaternions = root.get("attitude_quaternions")?.reals()?;
    if quaternions.len()
        != dates
            .len()
            .checked_mul(4)
            .ok_or_else(|| Error::invalid("attitude extent overflow"))?
    {
        return Err(Error::invalid("attitude shape"));
    }
    let attitudes = dates
        .into_iter()
        .zip(quaternions.chunks_exact(4))
        .map(|(d, q)| {
            Ok(AttitudeSample {
                gps_time: if d.absent() {
                    None
                } else {
                    Some(d.text()?.into())
                },
                quaternion: q.try_into().unwrap(),
            })
        })
        .collect::<Result<_>>()?;
    Ok(Datastrip {
        sensing_start: text(root, "sensing_start")?,
        sensing_stop: text(root, "sensing_stop")?,
        line_period_ms: root.get("line_period_ms")?.real()?,
        band_time_stamps: stamps,
        tdi_configuration,
        image_refining_flag: {
            let f = root.get("image_refining_flag")?;
            if f.absent() {
                None
            } else {
                Some(f.text()?.into())
            }
        },
        refined_corrections: corrections,
        orbit,
        attitudes,
        iers: Iers {
            ut1_minus_utc: iers.get("ut1_minus_utc")?.real()?,
            gps_minus_utc: iers.get("gps_minus_utc")?.real()?,
            gps_minus_tai: iers.get("gps_minus_tai")?.real()?,
            pole_u_arcsec: iers.get("pole_u_arcsec")?.real()?,
            pole_v_arcsec: iers.get("pole_v_arcsec")?.real()?,
        },
    })
}
pub fn transformation(root: Field<'_>) -> Result<FrameTransformation> {
    fn rotation(f: Field<'_>) -> Result<AxisRotation> {
        Ok(AxisRotation {
            axis: match f.get("axis")?.text()? {
                "X" => Axis::X,
                "Y" => Axis::Y,
                "Z" => Axis::Z,
                _ => return Err(Error::invalid("unknown GIPP rotation axis")),
            },
            value_mrad: f.get("value_mrad")?.real()?,
        })
    }
    Ok(FrameTransformation {
        r1: rotation(root.get("r1")?)?,
        r2: rotation(root.get("r2")?)?,
        r3: rotation(root.get("r3")?)?,
        scale_factor: root.get("scale_factor")?.real()?,
        combination_order: match root.get("combination_order")?.text()? {
            "NO_SCALE" => CombinationOrder::NoScale,
            "SCALE_THEN_ROTATION" => CombinationOrder::ScaleThenRotation,
            "ROTATION_THEN_SCALE" => CombinationOrder::RotationThenScale,
            _ => return Err(Error::invalid("unknown GIPP combination order")),
        },
    })
}
pub fn spacecraft(root: Field<'_>) -> Result<Gipp> {
    let root = data(root)?;
    let p = root.get("piloting_to_msi")?;
    let mut gipp = Gipp {
        viewing: BTreeMap::new(),
        piloting_to_msi: if p.absent() {
            None
        } else {
            Some(transformation(p)?)
        },
        msi_to_focal_plane: BTreeMap::new(),
        focal_plane_to_detector: BTreeMap::new(),
    };
    for f in root.get("msi_to_focal_plane")?.list()? {
        gipp.msi_to_focal_plane
            .insert(text(f, "key")?, transformation(f.get("value")?)?);
    }
    for f in root.get("focal_plane_to_detector")?.list()? {
        gipp.focal_plane_to_detector
            .entry(text(f, "key")?)
            .or_default()
            .insert(text(f, "detector")?, transformation(f.get("value")?)?);
    }
    Ok(gipp)
}
pub fn viewing(root: Field<'_>, band: &Band) -> Result<Vec<ViewingList>> {
    let root = data(root)?;
    if root.get("band_index")?.integer()? != band.index {
        return Err(Error::invalid(format!(
            "viewing GIPP band mismatch for {}",
            band.name
        )));
    }
    root.get("lists")?
        .list()?
        .into_iter()
        .map(|l| {
            let mut detectors = BTreeMap::new();
            for d in l.get("detectors")?.list()? {
                detectors.insert(
                    text(d, "detector")?,
                    (
                        d.get("tan_psi_x")?.reals()?.to_vec(),
                        d.get("tan_psi_y")?.reals()?.to_vec(),
                    ),
                );
            }
            Ok(ViewingList {
                tdi_config: text(l, "tdi_config")?,
                detectors,
            })
        })
        .collect()
}
fn data(root: Field<'_>) -> Result<Field<'_>> {
    let status = root.get("data_status")?.integer()?;
    if status != 0 {
        return Err(Error::new(
            if status == 5 { 2 } else { 1 },
            format!("GIPP typed data status {status}"),
        ));
    }
    root.get("data")
}
pub fn band(name: &str) -> Result<Band> {
    const NAMES: [&str; 13] = [
        "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
    ];
    const RES: [f64; 13] = [
        60., 10., 10., 10., 20., 20., 20., 10., 20., 60., 60., 20., 20.,
    ];
    let i = NAMES
        .iter()
        .position(|&n| n == name)
        .ok_or_else(|| Error::invalid(format!("unknown band {name}")))?;
    Ok(Band {
        name: name.into(),
        index: i as i64,
        number: [
            "1", "2", "3", "4", "5", "6", "7", "8", "8A", "9", "10", "11", "12",
        ][i]
            .into(),
        resolution: RES[i],
        focal_plane: if i >= 10 { "SWIR" } else { "VNIR" }.into(),
        tdi: ["B02", "B03", "B11", "B12"].contains(&name),
    })
}
