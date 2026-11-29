// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::memory::Buffer as Vec;
use roxmltree::{Document, Node, ParsingOptions};
use std::{borrow::Cow, str};

const ARGUMENT: i32 = 1;
const MALFORMED: i32 = 2;
const MISSING: i32 = 3;
const DOMAIN: i32 = 4;
const UNSUPPORTED: i32 = 5;
type Result<T> = std::result::Result<T, i32>;

enum Value {
    Null,
    Text(crate::memory::Text),
    Integer(i64),
    Real(f64),
    Reals(Vec<f64>),
    Integers(Vec<i64>),
    Record(Vec<(&'static str, Value)>),
    List(Vec<Value>),
}
use Value::{Integer, Integers, List, Null, Real, Reals, Text};
macro_rules! record {
    ($($key:literal: $value:expr),* $(,)?) => { Value::Record(vec![$(($key, $value)),*]) };
}
struct Entry {
    name: &'static str,
    value: Value,
    children: Vec<usize>,
}

struct MetadataOwner {
    entries: Vec<Entry>,
}
impl MetadataOwner {
    fn insert(&mut self, name: &'static str, value: Value) -> usize {
        let index = self.entries.len();
        self.entries.push(Entry {
            name,
            value: Null,
            children: Vec::new(),
        });
        let mut children = Vec::new();
        let value = match value {
            Value::Record(fields) => {
                for (name, value) in fields {
                    children.push(self.insert(name, value));
                }
                Value::Record(Vec::new())
            }
            List(values) => {
                for value in values {
                    children.push(self.insert("", value));
                }
                List(Vec::new())
            }
            value => value,
        };
        self.entries[index].value = value;
        self.entries[index].children = children;
        index
    }
}
fn child<'a, 'i>(node: Node<'a, 'i>, name: &str) -> Option<Node<'a, 'i>> {
    node.children()
        .find(|n| n.is_element() && n.tag_name().name() == name)
}
fn children<'a, 'i>(node: Node<'a, 'i>, name: &'a str) -> impl Iterator<Item = Node<'a, 'i>> {
    node.children()
        .filter(move |n| n.is_element() && n.tag_name().name() == name)
}
fn find<'a, 'i>(mut node: Node<'a, 'i>, names: &[&str]) -> Option<Node<'a, 'i>> {
    for name in names {
        node = child(node, name)?;
    }
    Some(node)
}
fn required<'a, 'i>(node: Node<'a, 'i>, name: &str) -> Result<Node<'a, 'i>> {
    child(node, name).ok_or(MISSING)
}
fn node_text<'a, 'i>(node: Node<'a, 'i>) -> Option<Cow<'a, str>> {
    let mut parts = node
        .children()
        .take_while(|n| !n.is_element())
        .filter(|n| n.is_text());
    let first = parts.next()?.text()?;
    let Some(second) = parts.next() else {
        return Some(Cow::Borrowed(first));
    };
    let mut value = first.to_owned();
    value.push_str(second.text().unwrap_or(""));
    for part in parts {
        value.push_str(part.text().unwrap_or(""));
    }
    Some(Cow::Owned(value))
}
fn trimmed(value: Cow<'_, str>) -> Cow<'_, str> {
    match value {
        Cow::Borrowed(s) => Cow::Borrowed(s.trim()),
        Cow::Owned(s) => Cow::Owned(s.trim().to_owned()),
    }
}
fn text<'a, 'i>(node: Node<'a, 'i>) -> Cow<'a, str> {
    trimmed(node_text(node).unwrap_or(Cow::Borrowed("")))
}
fn child_text<'a, 'i>(node: Node<'a, 'i>, name: &str) -> Option<Cow<'a, str>> {
    node.children()
        .filter(|n| n.is_element() && n.tag_name().name() == name)
        .find_map(node_text)
        .map(trimmed)
}
fn string(node: Node<'_, '_>) -> Value {
    Text(text(node).as_ref().into())
}
fn attr(node: Node<'_, '_>, name: &str) -> Value {
    Text(node.attribute(name).unwrap_or("").into())
}
fn required_text<'a, 'i>(node: Node<'a, 'i>, name: &str) -> Result<Cow<'a, str>> {
    let value = text(required(node, name)?);
    if value.is_empty() {
        Err(MISSING)
    } else {
        Ok(value)
    }
}
fn numeric_text(value: &str) -> Result<Cow<'_, str>> {
    let value = value.trim();
    if !value.is_ascii() {
        return Err(UNSUPPORTED);
    }
    if !value.contains('_') {
        return Ok(Cow::Borrowed(value));
    }
    let bytes = value.as_bytes();
    for (i, b) in bytes.iter().enumerate() {
        if *b == b'_'
            && (i == 0
                || i + 1 == bytes.len()
                || !bytes[i - 1].is_ascii_digit()
                || !bytes[i + 1].is_ascii_digit())
        {
            return Err(DOMAIN);
        }
    }
    Ok(Cow::Owned(value.replace('_', "")))
}
fn integer(value: impl AsRef<str>) -> Result<i64> {
    numeric_text(value.as_ref())?
        .parse::<i64>()
        .map_err(|e| match e.kind() {
            std::num::IntErrorKind::PosOverflow | std::num::IntErrorKind::NegOverflow => {
                UNSUPPORTED
            }
            _ => DOMAIN,
        })
}
fn real(value: impl AsRef<str>) -> Result<f64> {
    numeric_text(value.as_ref())?.parse().map_err(|_| DOMAIN)
}
fn numbers(value: impl AsRef<str>) -> Result<Vec<f64>> {
    value.as_ref().split_whitespace().map(real).collect()
}
fn int_attr(node: Node<'_, '_>, name: &str, default: &str) -> Result<Value> {
    Ok(Integer(integer(node.attribute(name).unwrap_or(default))?))
}
fn child_int(node: Node<'_, '_>, name: &str) -> Result<Value> {
    Ok(Integer(integer(required_text(node, name)?)?))
}
fn polynomial(node: Option<Node<'_, '_>>) -> Result<Value> {
    let Some(coefficients) = node.and_then(|n| child_text(n, "COEFFICIENTS")) else {
        return Ok(Null);
    };
    if coefficients.is_empty() {
        return Ok(Null);
    }
    Ok(Reals(numbers(coefficients)?))
}
fn xyz(node: Option<Node<'_, '_>>) -> Result<Value> {
    Ok(List(
        ["X", "Y", "Z"]
            .iter()
            .map(|axis| polynomial(node.and_then(|n| child(n, axis))))
            .collect::<Result<_>>()?,
    ))
}
fn refined(node: Node<'_, '_>) -> Result<Value> {
    let msi = child(node, "MSI_State");
    let focal = children(node, "Focal_Plane_State")
        .filter(|n| n.children().any(|c| c.is_element()))
        .map(|n| attr(n, "focalPlaneId"))
        .collect();
    Ok(record! {
        "spacecraft_position": child(node, "Spacecraft_Position").map(|n| xyz(Some(n))).transpose()?.unwrap_or(Null),
        "msi_rotation": xyz(msi.and_then(|n| child(n, "Rotation")))?,
        "msi_homothety_z": polynomial(msi.and_then(|n| find(n, &["Homothety", "Z"])))?,
        "focal_plane_corrections": List(focal),
    })
}
fn datastrip(root: Node<'_, '_>) -> Result<Value> {
    if root.tag_name().name() != "Level-1B_DataStrip_ID" {
        return Err(DOMAIN);
    }
    let datatake = find(root, &["General_Info", "Datatake_Info"]).ok_or(MISSING)?;
    let time = find(root, &["General_Info", "Datastrip_Time_Info"]).ok_or(MISSING)?;
    let sensor = find(root, &["Image_Data_Info", "Sensor_Configuration"]).ok_or(MISSING)?;
    let stamp = required(sensor, "Time_Stamp")?;
    let stamps = children(stamp, "Band_Time_Stamp").map(|band| {
        let detectors = children(band, "Detector").map(|d| Ok(record! {
            "detector": attr(d, "detectorId"),
            "reference_line": Integer(integer(child_text(d, "REFERENCE_LINE").filter(|s| !s.is_empty()).unwrap_or(Cow::Borrowed("1")))?),
            "gps_time": Text(child_text(d, "GPS_TIME").unwrap_or(Cow::Borrowed("")).as_ref().into()),
        })).collect::<Result<_>>()?;
        Ok(record! { "band": int_attr(band, "bandId", "-1")?, "detectors": List(detectors) })
    }).collect::<Result<_>>()?;
    let tdi = find(
        sensor,
        &["Acquisition_Configuration", "TDI_Configuration_List"],
    )
    .map(|n| {
        children(n, "TDI_CONFIGURATION")
            .map(|c| {
                Ok(record! {
                    "band": int_attr(c, "bandId", "-1")?, "value": string(c)
                })
            })
            .collect::<Result<Vec<_>>>()
    })
    .transpose()?
    .unwrap_or_default();
    let geometry = find(root, &["Image_Data_Info", "Geometric_Info"]);
    let corrections = geometry
        .and_then(|n| child(n, "Refined_Corrections_List"))
        .map(|n| {
            children(n, "Refined_Corrections")
                .map(refined)
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?
        .unwrap_or_default();
    let refining = geometry
        .and_then(|n| child(n, "Image_Refining"))
        .and_then(|n| n.attribute("flag"));
    let detectors = find(
        root,
        &["Image_Data_Info", "Granules_Information", "Detector_List"],
    );
    let positions = detectors.map(|n| children(n, "Detector").map(|d| {
        let positions = d.descendants().filter(|n| n.is_element() && n.tag_name().name() == "Granule")
            .filter_map(|g| child_text(g, "POSITION").map(|p| (g, p)))
            .map(|(g,p)| Ok(record! { "granule": attr(g, "granuleId"), "position": Integer(integer(p)?) })).collect::<Result<_>>()?;
        Ok(record! { "detector": attr(d, "detectorId"), "positions": List(positions) })
    }).collect::<Result<Vec<_>>>()).transpose()?.unwrap_or_default();
    let points = find(
        root,
        &[
            "Satellite_Ancillary_Data_Info",
            "Ephemeris",
            "GPS_Points_List",
        ],
    )
    .ok_or(MISSING)?;
    let mut gps_times = Vec::new();
    let mut gps_positions = Vec::new();
    let mut gps_velocities = Vec::new();
    for point in children(points, "GPS_Point") {
        let (Some(time), Some(position)) = (
            child_text(point, "GPS_TIME"),
            child_text(point, "POSITION_VALUES"),
        ) else {
            continue;
        };
        let values = position
            .split_whitespace()
            .map(integer)
            .collect::<Result<Vec<_>>>()?;
        if values.len() != 3 {
            return Err(DOMAIN);
        }
        gps_times.push(Text(time.as_ref().into()));
        gps_positions.extend(values);
        let velocity = numbers(required_text(point, "VELOCITY_VALUES")?)?;
        if velocity.len() != 3 || velocity.iter().any(|v| !v.is_finite()) {
            return Err(DOMAIN);
        }
        gps_velocities.extend(velocity);
    }
    let attitudes = find(
        root,
        &[
            "Satellite_Ancillary_Data_Info",
            "Attitudes",
            "Corrected_Attitudes",
        ],
    )
    .ok_or(MISSING)?;
    let mut attitude_times = Vec::new();
    let mut quaternions = Vec::new();
    for sample in children(attitudes, "Values") {
        let Some(quaternion) = child_text(sample, "QUATERNION_VALUES") else {
            continue;
        };
        let q = numbers(quaternion)?;
        if q.len() != 4 {
            return Err(DOMAIN);
        }
        quaternions.extend([q[3], q[0], q[1], q[2]]);
        attitude_times.push(
            child_text(sample, "GPS_TIME")
                .map(|s| Text(s.as_ref().into()))
                .unwrap_or(Null),
        );
    }
    if gps_times.is_empty() || attitude_times.is_empty() {
        return Err(MISSING);
    }
    let auxiliary = required(root, "Auxiliary_Data_Info")?;
    let bulletin = required(auxiliary, "IERS_Bulletin")?;
    let iers = record! {
        "ut1_minus_utc": Real(real(child_text(bulletin, "UT1_UTC").filter(|s| !s.is_empty()).unwrap_or(Cow::Borrowed("nan")))?),
        "gps_minus_utc": Real(real(child_text(bulletin, "GPS_TIME_UTC").filter(|s| !s.is_empty()).unwrap_or(Cow::Borrowed("nan")))?),
        "gps_minus_tai": Real(real(child_text(bulletin, "GPS_TIME_TAI").filter(|s| !s.is_empty()).unwrap_or(Cow::Borrowed("nan")))?),
        "pole_u_arcsec": Real(real(child_text(bulletin, "POLE_U_ANGLE").filter(|s| !s.is_empty()).unwrap_or(Cow::Borrowed("nan")))?),
        "pole_v_arcsec": Real(real(child_text(bulletin, "POLE_V_ANGLE").filter(|s| !s.is_empty()).unwrap_or(Cow::Borrowed("nan")))?),
    };
    let gipps =
        child(auxiliary, "GIPP_List")
            .map(|n| {
                children(n, "GIPP_FILENAME").map(|g| record! {
        "type": attr(g, "type"), "version": attr(g, "version"), "name": string(g),
    }).collect()
            })
            .unwrap_or_default();
    Ok(record! {
        "spacecraft": string(required(datatake, "SPACECRAFT_NAME")?),
        "datastrip_id": attr(root, "datastripIdentifier"),
        "processing_baseline": Text(unique_text(root, "PROCESSING_BASELINE")?.as_ref().into()),
        "datatake_type": string(required(datatake, "DATATAKE_TYPE")?),
        "sensing_start": string(required(time, "DATASTRIP_SENSING_START")?),
        "sensing_stop": string(required(time, "DATASTRIP_SENSING_STOP")?),
        "line_period_ms": Real(real(required_text(stamp, "LINE_PERIOD")?)?),
        "band_time_stamps": List(stamps), "tdi_configuration": List(tdi),
        "image_refining_flag": refining.map(|s| Text(s.into())).unwrap_or(Null),
        "refined_corrections": List(corrections), "granule_positions": List(positions),
        "gps_times": List(gps_times), "gps_positions_mm": Integers(gps_positions),
        "gps_velocities_mm_s": Reals(gps_velocities),
        "attitude_times": List(attitude_times), "attitude_quaternions": Reals(quaternions),
        "iers": iers, "gipp_list": List(gipps),
    })
}
fn unique_text<'a, 'i>(root: Node<'a, 'i>, name: &str) -> Result<Cow<'a, str>> {
    let mut matches = root
        .descendants()
        .filter(|n| n.is_element() && n.tag_name().name() == name);
    let first = matches.next().ok_or(MISSING)?;
    if matches.next().is_some() || text(first).is_empty() {
        return Err(MISSING);
    }
    Ok(text(first))
}
fn granule(root: Node<'_, '_>) -> Result<Value> {
    let mut sizes = Vec::new();
    for size in root
        .descendants()
        .filter(|n| n.is_element() && n.tag_name().name() == "Size")
    {
        let resolution = int_attr(size, "resolution", "0")?;
        if let (Some(rows), Some(columns)) = (child_text(size, "NROWS"), child_text(size, "NCOLS"))
        {
            sizes.push(record! {
                "resolution": resolution,
                "rows": Integer(integer(rows)?), "columns": Integer(integer(columns)?),
            });
        }
    }
    Ok(record! {
        "granule_id": Text(unique_text(root, "GRANULE_ID")?.as_ref().into()),
        "datastrip_id": Text(unique_text(root, "DATASTRIP_ID")?.as_ref().into()),
        "detector": Text(crate::memory::Text::formatted(format_args!("D{}", unique_text(root, "DETECTOR_ID")?))),
        "pixel_origin": Integer(integer(unique_text(root, "PIXEL_ORIGIN")?)?),
        "position": Integer(integer(unique_text(root, "POSITION")?)?), "sizes": List(sizes),
    })
}
fn viewing(root: Node<'_, '_>) -> Result<Value> {
    let data = required(root, "DATA")?;
    let mut lists = Vec::new();
    for list in children(data, "VIEWING_DIRECTIONS_LIST") {
        let mut detectors = Vec::new();
        for d in children(list, "VIEWING_DIRECTIONS") {
            let count = integer(
                node_text(required(d, "NB_OF_PIXELS")?)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(Cow::Borrowed("0")),
            )?;
            let x = numbers(text(required(d, "TAN_PSI_X_LIST")?))?;
            let y = numbers(text(required(d, "TAN_PSI_Y_LIST")?))?;
            if count < 0 {
                return Err(UNSUPPORTED);
            }
            if (x.len() as u64) < count as u64 || (y.len() as u64) < count as u64 {
                return Err(DOMAIN);
            }
            if x.len() as u64 != count as u64 || y.len() as u64 != count as u64 {
                return Err(UNSUPPORTED);
            }
            detectors.push(record! { "detector": attr(d, "detector_id"), "tan_psi_x": Reals(x), "tan_psi_y": Reals(y) });
        }
        lists
            .push(record! { "tdi_config": attr(list, "tdi_config"), "detectors": List(detectors) });
    }
    if lists.is_empty() {
        return Err(MISSING);
    }
    Ok(record! { "band_index": child_int(data, "BAND_ID")?, "lists": List(lists) })
}
fn rotation(node: Node<'_, '_>, name: &str) -> Result<Value> {
    let r = required(node, name)?;
    Ok(
        record! { "axis": attr(r, "axis"), "value_mrad": Real(real(node_text(r).filter(|s| !s.is_empty()).unwrap_or(Cow::Borrowed("0")))?) },
    )
}
fn transformation(node: Node<'_, '_>, scaled: bool) -> Result<Value> {
    let scale = if scaled {
        child(node, "SCALE_FACTOR")
    } else {
        None
    };
    let order = if scaled {
        child(node, "COMBINATION_ORDER")
    } else {
        None
    };
    Ok(record! {
        "r1": rotation(node, "R1")?, "r2": rotation(node, "R2")?, "r3": rotation(node, "R3")?,
        "scale_factor": Real(scale.and_then(node_text).filter(|s| !s.is_empty()).map(real).transpose()?.unwrap_or(1.0)),
        "combination_order": Text(order.and_then(node_text).filter(|s| !s.is_empty()).map(trimmed).unwrap_or(Cow::Borrowed("NO_SCALE")).as_ref().into()),
    })
}
fn spacecraft(root: Node<'_, '_>) -> Result<Value> {
    let data = required(root, "DATA")?;
    let piloting = child(data, "PILOTING_TO_MSI_FRAME")
        .map(|n| transformation(n, true))
        .transpose()?
        .unwrap_or(Null);
    let mut focal = Vec::new();
    let mut detectors = Vec::new();
    if let Some(node) = child(data, "MSI_TO_FOCAL_PLANE") {
        for (name, key) in [("MSI_TO_VNIR", "VNIR"), ("MSI_TO_SWIR", "SWIR")] {
            if let Some(n) = child(node, name) {
                focal.push(record! { "key": Text(key.into()), "value": transformation(n, true)? });
            }
        }
    }
    if let Some(node) = child(data, "FOCAL_PLANE_TO_DETECTOR") {
        for (name, key) in [
            ("FOCAL_PLANE_TO_DETECTOR_VNIR", "VNIR"),
            ("FOCAL_PLANE_TO_DETECTOR_SWIR", "SWIR"),
        ] {
            for n in children(node, name) {
                detectors.push(record! { "key": Text(key.into()), "detector": attr(n, "detector_id"), "value": transformation(n, false)? });
            }
        }
    }
    Ok(
        record! { "piloting_to_msi": piloting, "msi_to_focal_plane": List(focal), "focal_plane_to_detector": List(detectors) },
    )
}
fn declared_encoding(source: &[u8]) -> Option<String> {
    let declaration = if source.starts_with(b"<?xml ") {
        source
            .windows(2)
            .position(|b| b == b"?>")
            .map(|i| &source[..i])
            .unwrap_or_default()
    } else {
        &[]
    };
    declaration
        .windows(8)
        .position(|b| b == b"encoding")
        .and_then(|i| {
            let rest = &declaration[i + 8..];
            let quote = rest.iter().position(|b| *b == b'\'' || *b == b'"')?;
            let rest = &rest[quote + 1..];
            let end = rest.iter().position(|b| *b == declaration[i + 8 + quote])?;
            Some(String::from_utf8_lossy(&rest[..end]).to_ascii_lowercase())
        })
}
fn decode(source: &[u8]) -> Result<Cow<'_, str>> {
    if source.starts_with(&[0xff, 0xfe])
        || source.starts_with(&[0xfe, 0xff])
        || source.starts_with(b"<\0")
        || source.starts_with(b"\0<")
    {
        if source.len() % 2 != 0 {
            return Err(MALFORMED);
        }
        let little = source[0] == 0xff || source.starts_with(b"<\0");
        let offset = if source[0] == 0xff || source[0] == 0xfe {
            2
        } else {
            0
        };
        let words = source[offset..].chunks_exact(2).map(|b| {
            if little {
                u16::from_le_bytes([b[0], b[1]])
            } else {
                u16::from_be_bytes([b[0], b[1]])
            }
        });
        let decoded = char::decode_utf16(words)
            .collect::<std::result::Result<String, _>>()
            .map_err(|_| MALFORMED)?;
        return match declared_encoding(decoded.as_bytes()).as_deref() {
            None | Some("utf-16") => Ok(Cow::Owned(decoded)),
            Some("utf-16-le" | "utf-16-be") => Err(UNSUPPORTED),
            _ => Err(MALFORMED),
        };
    }
    let source = source.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(source);
    let encoding = declared_encoding(source);
    match encoding.as_deref() {
        Some("iso-8859-1" | "iso8859-1" | "latin-1" | "latin1") => {
            Ok(Cow::Owned(source.iter().map(|b| char::from(*b)).collect()))
        }
        Some("ascii" | "us-ascii") if !source.is_ascii() => Err(MALFORMED),
        None | Some("utf-8" | "utf8" | "ascii" | "us-ascii") => str::from_utf8(source)
            .map(Cow::Borrowed)
            .map_err(|_| MALFORMED),
        _ => Err(UNSUPPORTED),
    }
}

fn parse_xml(source: &[u8], kind: u32) -> Result<MetadataOwner> {
    if !(1..=5).contains(&kind) {
        return Err(ARGUMENT);
    }
    let text = decode(source)?;
    let document = Document::parse_with_options(
        &text,
        ParsingOptions {
            allow_dtd: true,
            ..ParsingOptions::default()
        },
    )
    .map_err(|_| MALFORMED)?;
    let root = document.root_element();
    let value = match kind {
        1 => datastrip(root)?,
        2 => granule(root)?,
        _ => {
            let version = required_text(required(root, "SPECIFIC_HEADER")?, "VERSION_NUMBER")?;
            let band_index = if kind == 3 {
                required(root, "DATA")
                    .and_then(|data| child_int(data, "BAND_ID"))
                    .unwrap_or(Null)
            } else {
                Null
            };
            let data = match kind {
                3 => viewing(root),
                4 => spacecraft(root),
                _ => Ok(Null),
            };
            let (data, status) = match data {
                Ok(value) => (value, 0),
                Err(status) => (Null, status),
            };
            let mut fields = vec![
                ("version", Text(version.as_ref().into())),
                ("data", data),
                ("data_status", Integer(status as i64)),
            ];
            if kind == 3 {
                fields.push(("band_index", band_index));
            }
            Value::Record(fields)
        }
    };
    let mut owner = MetadataOwner {
        entries: Vec::new(),
    };
    owner.insert("", value);
    Ok(owner)
}
