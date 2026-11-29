// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    math::*,
    metadata::{self, Document, Field},
    Error, Result,
};
use crate::memory::Map as BTreeMap;
use crate::memory::{Buffer as Vec, Text as String};
use std::path::Path;

pub const BAND_NAMES: [&str; 13] = [
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12",
];

pub fn read(path: &Path, kind: u32) -> Result<Document> {
    use std::io::Read;
    let mut file =
        std::fs::File::open(path).map_err(|e| Error::new(4, format!("{}: {e}", path.display())))?;
    let length = usize::try_from(
        file.metadata()
            .map_err(|e| Error::new(4, e.to_string()))?
            .len(),
    )
    .map_err(|_| Error::new(8, "metadata file extent"))?;
    let mut bytes = Vec::with_capacity(length);
    let mut chunk = [0u8; 8192];
    loop {
        let count = file
            .read(&mut chunk)
            .map_err(|e| Error::new(4, e.to_string()))?;
        if count == 0 {
            break;
        }
        bytes.extend(chunk[..count].iter().copied());
    }
    Document::parse(&bytes, kind)
}
fn text(f: Field<'_>, key: &str) -> Result<String> {
    Ok(f.get(key)?.text()?.into())
}
fn polynomial(f: Field<'_>) -> Result<Option<Vec<f64>>> {
    Ok(if f.absent() {
        None
    } else {
        Some(f.reals()?.iter().copied().collect())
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
                spacecraft_position: {
                    let value = r.get("spacecraft_position")?;
                    if value.absent() {
                        None
                    } else {
                        Some(xyz(value)?)
                    }
                },
                msi_rotation: xyz(r.get("msi_rotation")?)?,
                msi_homothety_z: polynomial(r.get("msi_homothety_z")?)?,
                focal_plane_corrections: r
                    .get("focal_plane_corrections")?
                    .list()?
                    .into_iter()
                    .map(|s| Ok(s.text()?.into()))
                    .collect::<Result<_>>()?,
            })
        })
        .collect::<Result<_>>()?;
    let dates = root.get("gps_times")?.list()?;
    let positions = root.get("gps_positions_mm")?.integers()?;
    let velocities = root.get("gps_velocities_mm_s")?.reals()?;
    if positions.len()
        != dates
            .len()
            .checked_mul(3)
            .ok_or_else(|| Error::invalid("orbit extent overflow"))?
    {
        return Err(Error::invalid("orbit shape"));
    }
    if velocities.len() != positions.len() {
        return Err(Error::invalid("velocity shape"));
    }
    let orbit = dates
        .into_iter()
        .zip(positions.chunks_exact(3))
        .zip(velocities.chunks_exact(3))
        .map(|((d, p), v)| {
            Ok(OrbitSample {
                gps_time: d.text()?.into(),
                position_mm: p.try_into().unwrap(),
                velocity_mm_s: v.try_into().unwrap(),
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
        let key = text(f, "key")?;
        if !gipp.focal_plane_to_detector.contains_key(&key) {
            gipp.focal_plane_to_detector
                .insert(key.clone(), BTreeMap::new());
        }
        gipp.focal_plane_to_detector
            .get_mut(&key)
            .unwrap()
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
                        d.get("tan_psi_x")?.reals()?.iter().copied().collect(),
                        d.get("tan_psi_y")?.reals()?.iter().copied().collect(),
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
        return Err(metadata::error(
            status,
            format!("GIPP typed data status {status}"),
        ));
    }
    root.get("data")
}
pub fn band(name: &str) -> Result<Band> {
    const RES: [f64; 13] = [
        60., 10., 10., 10., 20., 20., 20., 10., 20., 60., 60., 20., 20.,
    ];
    let i = BAND_NAMES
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

#[cfg(test)]
mod tests {
    use super::*;

    fn viewing_error(count: &str) -> Error {
        let source = format!(
            "<root><SPECIFIC_HEADER><VERSION_NUMBER>1</VERSION_NUMBER></SPECIFIC_HEADER>\
             <DATA><BAND_ID>1</BAND_ID><VIEWING_DIRECTIONS_LIST>\
             <VIEWING_DIRECTIONS detector_id='04'><NB_OF_PIXELS>{count}</NB_OF_PIXELS>\
             <TAN_PSI_X_LIST>0</TAN_PSI_X_LIST><TAN_PSI_Y_LIST>0</TAN_PSI_Y_LIST>\
             </VIEWING_DIRECTIONS></VIEWING_DIRECTIONS_LIST></DATA></root>"
        );
        let account = crate::memory::Account::new(1 << 20).unwrap();
        crate::memory::scope(&account, 0, || {
            let document = Document::parse(source.as_bytes(), 3).unwrap();
            viewing(document.root(), &band("B02").unwrap())
                .err()
                .unwrap()
        })
    }

    #[test]
    fn unsupported_viewing_extent_is_a_capability_refusal() {
        let error = viewing_error("-1");
        assert_eq!(error.kind, 2);
        assert!(error.detail.contains("GIPP typed data"));
    }

    #[test]
    fn malformed_and_short_viewing_extents_are_invalid() {
        for count in ["invalid", "2"] {
            let error = viewing_error(count);
            assert_eq!(error.kind, 1);
            assert!(error.detail.contains("GIPP typed data"));
        }
    }
}
