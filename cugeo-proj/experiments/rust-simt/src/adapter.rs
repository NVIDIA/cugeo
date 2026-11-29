// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

pub(crate) const REQUEST_SCHEMA: &str = "cugeo.proj.rust-simt-adapter-request.v1";
pub(crate) const RESPONSE_SCHEMA: &str = "cugeo.proj.rust-simt-adapter-response.v1";
const F64_ENCODING: &str = "raw-f64-le";
const STATUS_ENCODING: &str = "raw-u8";
pub(crate) const ACTION_PHASES: [&str; 4] = ["first_call", "warmup", "canonical", "canonical"];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Direction {
    Forward,
    Inverse,
}

impl Direction {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::Inverse => "inverse",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum EpochMode {
    Static,
    Fixed,
    PerRow,
}

impl EpochMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Fixed => "fixed",
            Self::PerRow => "per-row",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum AdapterOperation {
    Projection {
        source_crs: String,
        target_crs: String,
    },
    Geocentric {
        profile: u32,
        direction: Direction,
    },
    Helmert {
        profile: u32,
        direction: Direction,
        epoch_mode: EpochMode,
        coordinate_epoch: f64,
    },
    Frame {
        direction: Direction,
    },
}

impl AdapterOperation {
    fn uses_z(&self) -> bool {
        !matches!(self, Self::Projection { .. })
    }

    fn uses_epoch(&self) -> bool {
        matches!(self, Self::Helmert { .. })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AdapterRequest {
    pub(crate) device_ordinal: usize,
    pub(crate) row_count: usize,
    pub(crate) operation: AdapterOperation,
    pub(crate) input_x: PathBuf,
    pub(crate) input_y: PathBuf,
    pub(crate) input_z: Option<PathBuf>,
    pub(crate) input_epoch: Option<PathBuf>,
    pub(crate) output_x: PathBuf,
    pub(crate) output_y: PathBuf,
    pub(crate) output_z: Option<PathBuf>,
    pub(crate) output_epoch: Option<PathBuf>,
    pub(crate) output_status: PathBuf,
}

pub(crate) fn parse_request(bytes: &[u8]) -> Result<AdapterRequest, String> {
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|error| format!("request is not valid JSON: {error}"))?;
    let root = object(&value, "request")?;
    reject_unknown(
        root,
        "request",
        &[
            "schema",
            "device_ordinal",
            "row_count",
            "operation",
            "schedule",
            "inputs",
            "outputs",
        ],
    )?;
    let schema = require_string(root, "schema", "request")?;
    if schema != REQUEST_SCHEMA {
        return Err(format!(
            "request.schema must be `{REQUEST_SCHEMA}`, got `{schema}`"
        ));
    }

    let device_ordinal = require_usize(root, "device_ordinal", "request")?;
    if device_ordinal > i32::MAX as usize {
        return Err("request.device_ordinal exceeds the CUDA driver ordinal range".into());
    }
    let row_count = require_usize(root, "row_count", "request")?;
    if row_count == 0 {
        return Err("request.row_count must be greater than zero".into());
    }
    if row_count > u32::MAX as usize {
        return Err("request.row_count exceeds the Rust SIMT launch limit".into());
    }
    row_count
        .checked_mul(core::mem::size_of::<f64>())
        .ok_or_else(|| "request.row_count byte size overflows usize".to_owned())?;

    let operation = parse_operation(require_object(root, "operation", "request")?)?;

    let schedule = root
        .get("schedule")
        .ok_or_else(|| "request.schedule is required".to_owned())?
        .as_array()
        .ok_or_else(|| "request.schedule must be an array".to_owned())?;
    let observed_schedule: Result<Vec<_>, _> = schedule
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_str()
                .ok_or_else(|| format!("request.schedule[{index}] must be a string"))
        })
        .collect();
    if observed_schedule? != ACTION_PHASES {
        return Err(format!(
            "request.schedule must be exactly {:?}",
            ACTION_PHASES
        ));
    }

    let inputs = require_object(root, "inputs", "request")?;
    let uses_z = operation.uses_z();
    let uses_epoch = operation.uses_epoch();
    let input_keys = match (uses_z, uses_epoch) {
        (_, true) => &["x", "y", "z", "epoch"][..],
        (true, false) => &["x", "y", "z"][..],
        (false, false) => &["x", "y"][..],
    };
    reject_unknown(inputs, "request.inputs", input_keys)?;
    let input_x = parse_file(inputs, "x", F64_ENCODING, "request.inputs")?;
    let input_y = parse_file(inputs, "y", F64_ENCODING, "request.inputs")?;
    let input_z = uses_z
        .then(|| parse_file(inputs, "z", F64_ENCODING, "request.inputs"))
        .transpose()?;
    let input_epoch = uses_epoch
        .then(|| parse_file(inputs, "epoch", F64_ENCODING, "request.inputs"))
        .transpose()?;

    let outputs = require_object(root, "outputs", "request")?;
    let output_keys = match (uses_z, uses_epoch) {
        (_, true) => &["x", "y", "z", "epoch", "status"][..],
        (true, false) => &["x", "y", "z", "status"][..],
        (false, false) => &["x", "y", "status"][..],
    };
    reject_unknown(outputs, "request.outputs", output_keys)?;
    let output_x = parse_file(outputs, "x", F64_ENCODING, "request.outputs")?;
    let output_y = parse_file(outputs, "y", F64_ENCODING, "request.outputs")?;
    let output_z = uses_z
        .then(|| parse_file(outputs, "z", F64_ENCODING, "request.outputs"))
        .transpose()?;
    let output_epoch = uses_epoch
        .then(|| parse_file(outputs, "epoch", F64_ENCODING, "request.outputs"))
        .transpose()?;
    let output_status = parse_file(outputs, "status", STATUS_ENCODING, "request.outputs")?;

    let paths = [
        Some(&input_x),
        Some(&input_y),
        input_z.as_ref(),
        input_epoch.as_ref(),
        Some(&output_x),
        Some(&output_y),
        output_z.as_ref(),
        output_epoch.as_ref(),
        Some(&output_status),
    ];
    let unique: BTreeSet<_> = paths
        .iter()
        .flatten()
        .map(|path| path.as_os_str())
        .collect();
    if unique.len() != paths.iter().flatten().count() {
        return Err("request input and output paths must all be distinct".into());
    }

    Ok(AdapterRequest {
        device_ordinal,
        row_count,
        operation,
        input_x,
        input_y,
        input_z,
        input_epoch,
        output_x,
        output_y,
        output_z,
        output_epoch,
        output_status,
    })
}

fn parse_direction(operation: &Map<String, Value>) -> Result<Direction, String> {
    match require_string(operation, "direction", "request.operation")? {
        "forward" => Ok(Direction::Forward),
        "inverse" => Ok(Direction::Inverse),
        other => Err(format!(
            "request.operation.direction must be `forward` or `inverse`, got `{other}`"
        )),
    }
}

pub(crate) fn parse_operation(operation: &Map<String, Value>) -> Result<AdapterOperation, String> {
    let kind = require_string(operation, "kind", "request.operation")?;
    match kind {
        "projection" => parse_projection_operation(operation),
        "geocentric" => {
            reject_unknown(
                operation,
                "request.operation",
                &["kind", "profile", "direction"],
            )?;
            let profile = match require_string(operation, "profile", "request.operation")? {
                "epsg-4979-to-epsg-4978" => 1,
                "epsg-4326-height-zero-to-epsg-4978" => 2,
                "epsg-3857-height-zero-to-epsg-4978" => 3,
                "epsg-32631-height-zero-to-epsg-4978" => 4,
                other => return Err(format!("unsupported geocentric profile `{other}`")),
            };
            let direction = parse_direction(operation)?;
            if profile != 1 && direction == Direction::Inverse {
                return Err("the selected geocentric surface profile is forward-only".into());
            }
            Ok(AdapterOperation::Geocentric { profile, direction })
        }
        "helmert" => {
            reject_unknown(
                operation,
                "request.operation",
                &[
                    "kind",
                    "profile",
                    "direction",
                    "epoch_mode",
                    "coordinate_epoch",
                ],
            )?;
            let profile = match require_string(operation, "profile", "request.operation")? {
                "epsg-1840-qnd95-to-wgs84" => 1,
                "epsg-8048-gda94-to-gda2020" => 2,
                "epsg-7790-itrf2008-to-itrf2014" => 3,
                "epsg-8970-itrf2014-to-nad83-2011" => 4,
                other => return Err(format!("unsupported Helmert profile `{other}`")),
            };
            let direction = parse_direction(operation)?;
            let epoch_mode = match require_string(operation, "epoch_mode", "request.operation")? {
                "static" => EpochMode::Static,
                "fixed" => EpochMode::Fixed,
                "per-row" => EpochMode::PerRow,
                other => return Err(format!("unsupported Helmert epoch mode `{other}`")),
            };
            if (profile <= 2) != (epoch_mode == EpochMode::Static) {
                return Err("static Helmert profiles require static epoch mode and dynamic profiles require fixed or per-row mode".into());
            }
            let coordinate_epoch = match epoch_mode {
                EpochMode::Fixed => {
                    let value = require_f64(operation, "coordinate_epoch", "request.operation")?;
                    if !(1900.0..=2200.0).contains(&value) {
                        return Err("coordinate_epoch must be in 1900..=2200".into());
                    }
                    value
                }
                _ => {
                    if operation.contains_key("coordinate_epoch") {
                        return Err("coordinate_epoch is only valid for fixed epoch mode".into());
                    }
                    0.0
                }
            };
            Ok(AdapterOperation::Helmert {
                profile,
                direction,
                epoch_mode,
                coordinate_epoch,
            })
        }
        "frame" => {
            reject_unknown(operation, "request.operation", &["kind", "direction"])?;
            Ok(AdapterOperation::Frame {
                direction: parse_direction(operation)?,
            })
        }
        other => Err(format!("unsupported operation kind `{other}`")),
    }
}

fn parse_projection_operation(operation: &Map<String, Value>) -> Result<AdapterOperation, String> {
    reject_unknown(
        operation,
        "request.operation",
        &["kind", "source_crs", "target_crs"],
    )?;
    let source_crs = require_string(operation, "source_crs", "request.operation")?;
    let target_crs = require_string(operation, "target_crs", "request.operation")?;
    if source_crs.is_empty() || target_crs.is_empty() {
        return Err("request.operation CRS strings must not be empty".into());
    }
    if source_crs == target_crs {
        return Err("request.operation source and target CRS must differ".into());
    }
    Ok(AdapterOperation::Projection {
        source_crs: source_crs.to_owned(),
        target_crs: target_crs.to_owned(),
    })
}

fn object<'a>(value: &'a Value, name: &str) -> Result<&'a Map<String, Value>, String> {
    value
        .as_object()
        .ok_or_else(|| format!("{name} must be a JSON object"))
}

fn require_object<'a>(
    parent: &'a Map<String, Value>,
    key: &str,
    parent_name: &str,
) -> Result<&'a Map<String, Value>, String> {
    parent
        .get(key)
        .ok_or_else(|| format!("{parent_name}.{key} is required"))
        .and_then(|value| object(value, &format!("{parent_name}.{key}")))
}

fn require_string<'a>(
    parent: &'a Map<String, Value>,
    key: &str,
    parent_name: &str,
) -> Result<&'a str, String> {
    parent
        .get(key)
        .ok_or_else(|| format!("{parent_name}.{key} is required"))?
        .as_str()
        .ok_or_else(|| format!("{parent_name}.{key} must be a string"))
}

fn require_u64(parent: &Map<String, Value>, key: &str, parent_name: &str) -> Result<u64, String> {
    parent
        .get(key)
        .ok_or_else(|| format!("{parent_name}.{key} is required"))?
        .as_u64()
        .ok_or_else(|| format!("{parent_name}.{key} must be a non-negative integer"))
}

fn require_f64(parent: &Map<String, Value>, key: &str, parent_name: &str) -> Result<f64, String> {
    let value = parent
        .get(key)
        .ok_or_else(|| format!("{parent_name}.{key} is required"))?
        .as_f64()
        .ok_or_else(|| format!("{parent_name}.{key} must be a finite number"))?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("{parent_name}.{key} must be a finite number"))
    }
}

fn require_usize(
    parent: &Map<String, Value>,
    key: &str,
    parent_name: &str,
) -> Result<usize, String> {
    usize::try_from(require_u64(parent, key, parent_name)?)
        .map_err(|_| format!("{parent_name}.{key} does not fit usize"))
}

fn require_literal<'a>(value: &'a str, expected: &str, name: &str) -> Result<&'a str, String> {
    if value == expected {
        Ok(value)
    } else {
        Err(format!("{name} must be `{expected}`, got `{value}`"))
    }
}

fn reject_unknown(object: &Map<String, Value>, name: &str, allowed: &[&str]) -> Result<(), String> {
    if let Some(key) = object.keys().find(|key| !allowed.contains(&key.as_str())) {
        Err(format!("{name}.{key} is not defined by {REQUEST_SCHEMA}"))
    } else {
        Ok(())
    }
}

fn parse_file(
    parent: &Map<String, Value>,
    key: &str,
    expected_encoding: &str,
    parent_name: &str,
) -> Result<PathBuf, String> {
    let name = format!("{parent_name}.{key}");
    let file = require_object(parent, key, parent_name)?;
    reject_unknown(file, &name, &["path", "encoding"])?;
    let path = require_string(file, "path", &name)?;
    if path.is_empty() {
        return Err(format!("{name}.path must not be empty"));
    }
    require_string(file, "encoding", &name)
        .and_then(|value| require_literal(value, expected_encoding, &format!("{name}.encoding")))?;
    Ok(PathBuf::from(path))
}

pub(crate) fn decode_f64_le(
    bytes: &[u8],
    row_count: usize,
    name: &str,
) -> Result<Vec<f64>, String> {
    let expected = row_count
        .checked_mul(core::mem::size_of::<f64>())
        .ok_or_else(|| format!("{name} byte size overflows usize"))?;
    if bytes.len() != expected {
        return Err(format!(
            "{name} has {} bytes; expected exactly {expected} for {row_count} rows",
            bytes.len()
        ));
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| f64::from_le_bytes(*chunk))
        .collect())
}

pub(crate) fn encode_f64_le(values: &[f64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(core::mem::size_of_val(values));
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

pub(crate) fn response_json(
    request: &AdapterRequest,
    device_event_durations_ms: &[f32; 4],
    implementation: &str,
    _select_utm: impl FnOnce() -> cugeo_proj::Result<u32>,
) -> Result<Vec<u8>, serde_json::Error> {
    let actions: Vec<_> = ACTION_PHASES
        .iter()
        .zip(device_event_durations_ms)
        .enumerate()
        .map(|(index, (phase, duration_ms))| {
            json!({
                "ordinal": index,
                "phase": phase,
                "sample_index": match (*phase, index) {
                    ("canonical", 2) => Some(0),
                    ("canonical", 3) => Some(1),
                    _ => None,
                },
                "duration_ns": (f64::from(*duration_ms) * 1_000_000.0).round() as u64
            })
        })
        .collect();
    let operation = match &request.operation {
        AdapterOperation::Projection {
            source_crs,
            target_crs,
        } => json!({
            "kind": "projection",
            "source_crs": source_crs,
            "target_crs": target_crs
        }),
        AdapterOperation::Geocentric { profile, direction } => json!({
            "kind": "geocentric",
            "profile": geocentric_profile_name(*profile),
            "direction": direction.as_str()
        }),
        AdapterOperation::Helmert {
            profile,
            direction,
            epoch_mode,
            coordinate_epoch,
        } => json!({
            "kind": "helmert",
            "profile": helmert_profile_name(*profile),
            "direction": direction.as_str(),
            "epoch_mode": epoch_mode.as_str(),
            "coordinate_epoch": (*epoch_mode == EpochMode::Fixed).then_some(coordinate_epoch)
        }),
        AdapterOperation::Frame { direction } => json!({
            "kind": "frame",
            "direction": direction.as_str()
        }),
    };
    let mut outputs = Map::new();
    outputs.insert(
        "x".into(),
        file_json(&request.output_x, F64_ENCODING, request.row_count * 8),
    );
    outputs.insert(
        "y".into(),
        file_json(&request.output_y, F64_ENCODING, request.row_count * 8),
    );
    if let Some(path) = &request.output_z {
        outputs.insert(
            "z".into(),
            file_json(path, F64_ENCODING, request.row_count * 8),
        );
    }
    if let Some(path) = &request.output_epoch {
        outputs.insert(
            "epoch".into(),
            file_json(path, F64_ENCODING, request.row_count * 8),
        );
    }
    outputs.insert(
        "status".into(),
        file_json(&request.output_status, STATUS_ENCODING, request.row_count),
    );
    serde_json::to_vec_pretty(&json!({
        "schema": RESPONSE_SCHEMA,
        "status": "ok",
        "backend": {
            "name": "cuda-oxide",
            "implementation": implementation,
            "proj_version": cugeo_proj::experimental::proj_version(),
            "crate_version": env!("CARGO_PKG_VERSION"),
            "cuda_oxide_revision": "6abfaa091e29a6275c1943895bfbc97efa306e98"
        },
        "device_ordinal": request.device_ordinal,
        "operation": operation,
        "row_count": request.row_count,
        "timing": {
            "owner": "cugeo-proj-rust-simt-adapter",
            "clock": "cuda-event",
            "source_unit": "f32-milliseconds",
            "boundary": "each action is one device-resident Rust SIMT kernel launch; context/module setup, allocation, host-device transfer, output materialization, and file I/O excluded",
            "actions": actions
        },
        "outputs": outputs
    }))
}

fn geocentric_profile_name(profile: u32) -> &'static str {
    match profile {
        1 => "epsg-4979-to-epsg-4978",
        2 => "epsg-4326-height-zero-to-epsg-4978",
        3 => "epsg-3857-height-zero-to-epsg-4978",
        4 => "epsg-32631-height-zero-to-epsg-4978",
        _ => unreachable!("validated geocentric profile"),
    }
}

fn helmert_profile_name(profile: u32) -> &'static str {
    match profile {
        1 => "epsg-1840-qnd95-to-wgs84",
        2 => "epsg-8048-gda94-to-gda2020",
        3 => "epsg-7790-itrf2008-to-itrf2014",
        4 => "epsg-8970-itrf2014-to-nad83-2011",
        _ => unreachable!("validated Helmert profile"),
    }
}

fn file_json(path: &Path, encoding: &str, byte_count: usize) -> Value {
    json!({
        "path": path.to_string_lossy(),
        "encoding": encoding,
        "byte_count": byte_count
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request_value() -> Value {
        json!({
            "schema": REQUEST_SCHEMA,
            "device_ordinal": 2,
            "row_count": 2,
            "operation": {
                "kind": "projection",
                "source_crs": "EPSG:4326",
                "target_crs": "EPSG:32731"
            },
            "schedule": ACTION_PHASES,
            "inputs": {
                "x": {"path": "/tmp/input-x.bin", "encoding": F64_ENCODING},
                "y": {"path": "/tmp/input-y.bin", "encoding": F64_ENCODING}
            },
            "outputs": {
                "x": {"path": "/tmp/output-x.bin", "encoding": F64_ENCODING},
                "y": {"path": "/tmp/output-y.bin", "encoding": F64_ENCODING},
                "status": {"path": "/tmp/status.bin", "encoding": STATUS_ENCODING}
            }
        })
    }

    fn helmert_request_value() -> Value {
        let mut value = request_value();
        value["operation"] = json!({
            "kind": "helmert",
            "profile": "epsg-7790-itrf2008-to-itrf2014",
            "direction": "forward",
            "epoch_mode": "per-row"
        });
        value["inputs"]["z"] = json!({"path": "/tmp/input-z.bin", "encoding": F64_ENCODING});
        value["inputs"]["epoch"] =
            json!({"path": "/tmp/input-epoch.bin", "encoding": F64_ENCODING});
        value["outputs"]["z"] = json!({"path": "/tmp/output-z.bin", "encoding": F64_ENCODING});
        value["outputs"]["epoch"] =
            json!({"path": "/tmp/output-epoch.bin", "encoding": F64_ENCODING});
        value
    }

    fn parse(value: &Value) -> Result<AdapterRequest, String> {
        parse_request(&serde_json::to_vec(value).unwrap())
    }

    #[test]
    fn parses_projection_request_without_cuda() {
        let parsed = parse(&request_value()).unwrap();
        assert_eq!(parsed.device_ordinal, 2);
        assert_eq!(parsed.row_count, 2);
        assert_eq!(
            parsed.operation,
            AdapterOperation::Projection {
                source_crs: "EPSG:4326".into(),
                target_crs: "EPSG:32731".into()
            }
        );
        assert_eq!(parsed.input_x, PathBuf::from("/tmp/input-x.bin"));
        assert_eq!(parsed.input_z, None);
        assert_eq!(parsed.output_epoch, None);
        assert_eq!(parsed.output_status, PathBuf::from("/tmp/status.bin"));
    }

    #[test]
    fn rejects_wrong_schema_unknown_fields_and_invalid_setup() {
        for schema in [
            "cugeo.proj.rust-simt-adapter-request.v2",
            "cugeo.proj.rust-simt-adapter-request.v99",
            RESPONSE_SCHEMA,
        ] {
            let mut value = request_value();
            value["schema"] = json!(schema);
            assert!(parse(&value).is_err(), "{schema}");
        }

        let mut value = request_value();
        value["surprise"] = json!(true);
        assert!(parse(&value).is_err());

        let mut value = request_value();
        value["operation"] = json!({
            "kind": "utm",
            "direction": "forward",
            "zone": 31,
            "hemisphere": "north"
        });
        assert!(parse(&value).is_err());

        let mut value = request_value();
        value["operation"]["target_crs"] = value["operation"]["source_crs"].clone();
        assert!(parse(&value).is_err());

        let mut value = request_value();
        value["row_count"] = json!(0);
        assert!(parse(&value).is_err());

        let mut value = request_value();
        value["device_ordinal"] = json!(i64::from(i32::MAX) + 1);
        assert!(parse(&value).is_err());

        let mut value = request_value();
        value["schedule"] = json!(["warmup", "canonical", "canonical"]);
        assert!(parse(&value).is_err());

        let mut value = request_value();
        value["inputs"]["x"]["encoding"] = json!("native-f64");
        assert!(parse(&value).is_err());

        let mut value = request_value();
        value["outputs"]["x"]["path"] = value["inputs"]["x"]["path"].clone();
        assert!(parse(&value).is_err());
    }

    #[test]
    fn operation_kind_selects_required_files() {
        let mut value = request_value();
        value["inputs"]["z"] = json!({"path": "/tmp/input-z.bin", "encoding": F64_ENCODING});
        assert!(parse(&value).is_err());

        let mut value = helmert_request_value();
        value["operation"] = json!({"kind": "frame", "direction": "inverse"});
        assert!(parse(&value).is_err());
        value["inputs"].as_object_mut().unwrap().remove("epoch");
        value["outputs"].as_object_mut().unwrap().remove("epoch");
        let parsed = parse(&value).unwrap();
        assert_eq!(
            parsed.operation,
            AdapterOperation::Frame {
                direction: Direction::Inverse
            }
        );
        assert_eq!(parsed.input_z, Some(PathBuf::from("/tmp/input-z.bin")));
        assert_eq!(parsed.input_epoch, None);

        value["inputs"].as_object_mut().unwrap().remove("z");
        assert!(parse(&value).is_err());

        let mut value = helmert_request_value();
        value["outputs"].as_object_mut().unwrap().remove("epoch");
        assert!(parse(&value).is_err());
    }

    #[test]
    fn parses_coordinate_operation_request_without_cuda() {
        let parsed = parse(&helmert_request_value()).unwrap();
        assert_eq!(
            parsed.operation,
            AdapterOperation::Helmert {
                profile: 3,
                direction: Direction::Forward,
                epoch_mode: EpochMode::PerRow,
                coordinate_epoch: 0.0,
            }
        );
        assert_eq!(parsed.input_z, Some(PathBuf::from("/tmp/input-z.bin")));
        assert_eq!(
            parsed.output_epoch,
            Some(PathBuf::from("/tmp/output-epoch.bin"))
        );
        let response: Value = serde_json::from_slice(
            &response_json(
                &parsed,
                &[0.25, 0.20, 0.19, 0.18],
                "rust-simt-helmert-fp64-v1",
                || Ok(crate::selected_utm_runtime()?.arithmetic),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(response["schema"], RESPONSE_SCHEMA);
        assert_eq!(
            response["backend"]["proj_version"],
            cugeo_proj::experimental::proj_version()
        );
        assert_eq!(response["operation"]["kind"], "helmert");
        assert_eq!(response["operation"]["epoch_mode"], "per-row");
        assert_eq!(response["outputs"]["z"]["byte_count"], 16);
        assert_eq!(response["outputs"]["epoch"]["byte_count"], 16);
    }

    #[test]
    fn non_utm_response_metadata_survives_utm_selection_failure() {
        eprintln!(
            "actual UTM capability: {:?}",
            cugeo_proj::UtmProfile::current()
        );
        let reference = cugeo_proj::Plan::from_epsg(4326, 3857, None).unwrap();
        let registry: Value =
            serde_json::from_str(include_str!("../../../registry/operations.json")).unwrap();
        let geocentric = registry["coordinate_operations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|operation| operation["family"] == "geocentric-conversion")
            .unwrap();
        let mut requests = Vec::new();
        for (source, target) in [("EPSG:4326", "EPSG:3857"), ("EPSG:3857", "EPSG:4326")] {
            let mut value = request_value();
            value["operation"] =
                json!({"kind":"projection", "source_crs":source, "target_crs":target});
            requests.push(parse(&value).unwrap());
        }
        for contract in geocentric["profiles"].as_array().unwrap() {
            for direction in contract["directions"].as_array().unwrap() {
                let mut value = helmert_request_value();
                value["operation"] =
                    json!({"kind":"geocentric", "profile":contract["id"], "direction":direction});
                value["inputs"].as_object_mut().unwrap().remove("epoch");
                value["outputs"].as_object_mut().unwrap().remove("epoch");
                requests.push(parse(&value).unwrap());
            }
        }
        requests.push(parse(&helmert_request_value()).unwrap());
        for direction in ["forward", "inverse"] {
            let mut value = helmert_request_value();
            value["operation"] = json!({"kind":"frame", "direction":direction});
            value["inputs"].as_object_mut().unwrap().remove("epoch");
            value["outputs"].as_object_mut().unwrap().remove("epoch");
            requests.push(parse(&value).unwrap());
        }
        for request in requests {
            let mut demanded = false;
            let response =
                response_json(&request, &[0.25, 0.20, 0.19, 0.18], "protocol-test", || {
                    demanded = true;
                    Err(cugeo_proj::Error::Unsupported(
                        "test-only unclassified arithmetic".into(),
                    ))
                });
            assert!(
                response.is_ok(),
                "response metadata must not require UTM arithmetic: {response:?}"
            );
            assert!(!demanded, "response metadata must not evaluate selection");
            let response: Value = serde_json::from_slice(&response.unwrap()).unwrap();
            assert_eq!(
                response["backend"]["proj_version"],
                reference.explain().proj_version
            );
            assert_eq!(response["row_count"], request.row_count);
            assert_eq!(
                response["outputs"]["x"]["path"],
                request.output_x.to_str().unwrap()
            );
            assert_eq!(
                response["outputs"]["x"]["byte_count"],
                request.row_count * 8
            );
            assert_eq!(
                response["outputs"]["status"]["path"],
                request.output_status.to_str().unwrap()
            );
            assert_eq!(
                response["outputs"]["status"]["byte_count"],
                request.row_count
            );
            assert_eq!(
                response["outputs"].get("z").is_some(),
                request.output_z.is_some()
            );
            assert_eq!(
                response["outputs"].get("epoch").is_some(),
                request.output_epoch.is_some()
            );
        }
    }

    #[test]
    fn raw_f64_encoding_is_little_endian_and_exact_length() {
        let values = [1.0, -0.0, f64::from_bits(0x7ff8_0000_0000_002a)];
        let bytes = encode_f64_le(&values);
        assert_eq!(&bytes[..8], &1.0f64.to_le_bytes());
        let decoded = decode_f64_le(&bytes, values.len(), "x").unwrap();
        assert_eq!(decoded[0].to_bits(), values[0].to_bits());
        assert_eq!(decoded[1].to_bits(), values[1].to_bits());
        assert_eq!(decoded[2].to_bits(), values[2].to_bits());
        assert!(decode_f64_le(&bytes[..bytes.len() - 1], values.len(), "x").is_err());
    }

    #[test]
    fn serializes_response_with_backend_timing_and_outputs() {
        let request = parse(&request_value()).unwrap();
        let response: Value = serde_json::from_slice(
            &response_json(
                &request,
                &[0.25, 0.20, 0.19, 0.18],
                "rust-simt-tmerc-general-fp64-v1",
                || Ok(crate::selected_utm_runtime()?.arithmetic),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(response["schema"], RESPONSE_SCHEMA);
        assert_eq!(
            response["backend"]["proj_version"],
            cugeo_proj::experimental::proj_version()
        );
        assert_eq!(
            response["backend"]["implementation"],
            "rust-simt-tmerc-general-fp64-v1"
        );
        assert_eq!(
            response["operation"],
            json!({
                "kind": "projection",
                "source_crs": "EPSG:4326",
                "target_crs": "EPSG:32731"
            })
        );
        assert_eq!(response["timing"]["clock"], "cuda-event");
        assert_eq!(response["timing"]["owner"], "cugeo-proj-rust-simt-adapter");
        assert_eq!(response["timing"]["actions"][0]["phase"], "first_call");
        assert_eq!(response["timing"]["actions"][0]["duration_ns"], 250_000);
        assert_eq!(response["timing"]["actions"][2]["sample_index"], 0);
        assert_eq!(response["timing"]["actions"][3]["sample_index"], 1);
        assert_eq!(response["outputs"]["x"]["byte_count"], 16);
        assert!(response["outputs"].get("z").is_none());
        assert_eq!(response["outputs"]["status"]["encoding"], STATUS_ENCODING);
    }
}
