// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Query output writers: GeoParquet rewrite of a local relation and PostgreSQL-style
//! TSV rendering (type names, dates, float8 text, bytea hex and text escaping).
//! Dates and timestamps print as PostgreSQL ISO text.
//! Intervals print as signed microsecond (or millisecond) counts: a duration
//! is one count, while PostgreSQL's interval text depends on a day/time split
//! that the count does not carry (`timestamp - timestamp` justifies hours into
//! days; a SUM of intervals does not).

#[cfg(feature = "cudf-request")]
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryOutputError {
    Inference,
    Missing,
    Ambiguous,
    NotGeometry,
}

impl std::fmt::Display for GeometryOutputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Inference => {
                "geometry requires an explicit label unless exactly one Geometry output exists"
            }
            Self::Missing => "geometry label is missing from the result",
            Self::Ambiguous => "geometry label names multiple outputs",
            Self::NotGeometry => "selected output is not typed Geometry",
        })
    }
}

impl std::error::Error for GeometryOutputError {}

/// Select one canonical Geometry output by exact label, or infer its ordinal
/// only when exactly one exists. Binary and Geography are not candidates.
///
/// # Errors
/// Returns `Missing` or `Ambiguous` for an explicit label, `NotGeometry`
/// for a nongeometry match, or `Inference` unless exactly one geometry exists.
pub fn geometry_output(
    fields: &[cugeo_geometry_plan::Field],
    geometry: Option<&str>,
) -> Result<usize, GeometryOutputError> {
    use cugeo_geometry_plan::DataType;
    let mut matches = fields.iter().enumerate().filter(|(_, field)| {
        geometry.map_or_else(
            || matches!(field.value_type.data, DataType::Geometry(_)),
            |label| field.name == label,
        )
    });
    let Some((ordinal, field)) = matches.next() else {
        return Err(if geometry.is_some() {
            GeometryOutputError::Missing
        } else {
            GeometryOutputError::Inference
        });
    };
    if matches.next().is_some() {
        return Err(if geometry.is_some() {
            GeometryOutputError::Ambiguous
        } else {
            GeometryOutputError::Inference
        });
    }
    if !matches!(field.value_type.data, DataType::Geometry(_)) {
        return Err(GeometryOutputError::NotGeometry);
    }
    Ok(ordinal)
}

/// Rewrite one local Parquet relation as GeoParquet 1.1 (see
/// [`crate::geoparquet_write`]) in a fresh native context of the bootstrapped
/// image: the Rust plan selects the projection, covering and CRS; the device
/// decodes the WKB column and the native writer re-encodes it with a bbox
/// covering whose row-group statistics bbox pruning reads back. A request the
/// plan refuses fails at [`FileQueryStage::PhysicalLowering`] in the planner
/// layer; a failure of the native write path at [`FileQueryStage::Execution`],
/// with its native status when the native image raised it.
///
/// # Errors
/// Returns image/device/bootstrap failures, or staged source, write-plan,
/// resource, device or output-file failures.
#[cfg(feature = "cudf-request")]
pub fn write_local_geoparquet(
    request: &crate::geoparquet_write::GeoParquetWriteRequest,
    bootstrap: &NativeQueryBootstrap,
) -> Result<
    (
        crate::geoparquet_write::GeoParquetWritePlan,
        crate::geoparquet_write::GeoParquetWriteSummary,
    ),
    LocalFileQueryError,
> {
    let device_memory = PrimaryDeviceMemory::query(0)?;
    // SAFETY: process bootstrap supplies the explicitly selected image path,
    // the same one `load` receives below.
    let image = unsafe { NativeGroupedRequestRuntime::preload(&bootstrap.library) }
        .map_err(LocalFileQueryError::image_load)?;
    let room = session_device_room(&image, device_memory.device, None)?;
    let resources = local_file_development_resources(
        0,
        room.bytes(),
        device_memory.total,
        host_memory_bytes(),
        0,
    )?;
    let mut runtime_config = NativeGroupedRuntimeConfig::new(resources);
    runtime_config.expected_backend_digest = bootstrap.expected_backend_digest;
    runtime_config.set_process_owner();
    // SAFETY: process bootstrap supplies the explicitly selected image path,
    // plus an optional independently pinned digest.
    let mut runtime =
        unsafe { NativeGroupedRequestRuntime::load(&bootstrap.library, runtime_config) }
            .map_err(LocalFileQueryError::image_load)?;
    let mut context =
        FileQueryRuntime::create_context(&mut runtime, GroupedRequestLimits::default())
            .map_err(|error| native_query_error(FileQueryStage::ContextCreation, error))?;
    drop(device_memory);
    let result = runtime
        .write_geoparquet(&mut context, request)
        .map_err(|error| match error {
            crate::native_grouped_request::GeoParquetWriteError::Plan(error) => {
                LocalFileQueryError::Failed(FileQueryError::geoparquet_write_plan(&error))
            }
            crate::native_grouped_request::GeoParquetWriteError::Native(error) => {
                native_query_error(FileQueryStage::Execution, error)
            }
        });
    FileQueryRuntime::release_context(&mut runtime, context);
    result
}

/// The PostgreSQL name (`format_type` without a typmod) of the type a result
/// column publishes: exact decimals and NUMERIC text are both `numeric`, and
/// every timestamp or duration unit is `timestamp without time zone` or
/// `interval`.
pub fn postgres_type_name(data: &cugeo_geometry_plan::DataType) -> String {
    use cugeo_geometry_plan::DataType;
    match data {
        DataType::Boolean => "boolean".into(),
        DataType::Int32 => "integer".into(),
        DataType::Int64 => "bigint".into(),
        DataType::Float64 => "double precision".into(),
        DataType::Binary => "bytea".into(),
        DataType::Text { .. } => "text".into(),
        DataType::Decimal { .. } | DataType::Numeric => "numeric".into(),
        DataType::Timestamp { .. } => "timestamp without time zone".into(),
        DataType::Date => "date".into(),
        DataType::Duration { .. } => "interval".into(),
        DataType::Geometry(_) => "geometry".into(),
        DataType::Geography(_) => "geography".into(),
        DataType::Opaque {
            namespace, name, ..
        } => format!("{namespace}.{name}"),
    }
}

/// Write deterministic PostgreSQL COPY-style TSV with uppercase EWKB hex.
///
/// # Errors
/// Returns `Query` before writing for ISO WKB columns, or after the header
/// for an unaddressable row count. Returns `Output` for formatting, writing
/// or flushing failures.
#[cfg(feature = "cudf-request")]
pub fn write_tsv(
    result: &GroupedHostResult,
    mut output: impl io::Write,
) -> Result<(), LocalFileQueryError> {
    if let Some(column) = result.columns().iter().find(|column| {
        column.geometry_encoding() == Some(crate::file_query::ResultGeometryEncoding::IsoWkb)
    }) {
        return Err(LocalFileQueryError::Query(format!(
            "result column {} is ISO WKB geometry, which has no PostgreSQL text output",
            column.field().name
        )));
    }
    for (index, column) in result.columns().iter().enumerate() {
        if index != 0 {
            output
                .write_all(b"\t")
                .map_err(LocalFileQueryError::Output)?;
        }
        write_escaped(&mut output, &column.field().name)?;
    }
    output
        .write_all(b"\n")
        .map_err(LocalFileQueryError::Output)?;

    for row in 0..usize::try_from(result.row_count()).map_err(|_| {
        LocalFileQueryError::Query("result row count is not host-addressable".into())
    })? {
        for (index, column) in result.columns().iter().enumerate() {
            if index != 0 {
                output
                    .write_all(b"\t")
                    .map_err(LocalFileQueryError::Output)?;
            }
            if column.validity().is_some_and(|validity| validity[row] == 0) {
                output
                    .write_all(b"\\N")
                    .map_err(LocalFileQueryError::Output)?;
                continue;
            }
            match column.values() {
                HostColumnValues::Boolean(values) => output
                    .write_all(if values[row] == 0 { b"false" } else { b"true" })
                    .map_err(LocalFileQueryError::Output)?,
                HostColumnValues::Int32(values)
                    if column.field().value_type.data == cugeo_geometry_plan::DataType::Date =>
                {
                    write_date(&mut output, values[row])?
                }
                HostColumnValues::Int32(values) => {
                    write!(output, "{}", values[row]).map_err(LocalFileQueryError::Output)?
                }
                HostColumnValues::Int64(values) => match column.field().value_type.data {
                    cugeo_geometry_plan::DataType::Timestamp { unit } => {
                        write_timestamp(&mut output, values[row], unit)?
                    }
                    _ => write!(output, "{}", values[row]).map_err(LocalFileQueryError::Output)?,
                },
                HostColumnValues::Float64(values) => write_float8(&mut output, values[row])?,
                HostColumnValues::Text(values) => write_escaped(&mut output, &values[row])?,
                HostColumnValues::Binary(values)
                    if matches!(
                        column.field().value_type.data,
                        cugeo_geometry_plan::DataType::Geometry(_)
                            | cugeo_geometry_plan::DataType::Geography(_)
                    ) =>
                {
                    write_geometry_hex(&mut output, &values[row])?
                }
                HostColumnValues::Binary(values) => write_bytea_hex(&mut output, &values[row])?,
            }
        }
        output
            .write_all(b"\n")
            .map_err(LocalFileQueryError::Output)?;
    }
    output.flush().map_err(LocalFileQueryError::Output)
}

#[cfg(feature = "cudf-request")]
fn write_float8(output: &mut impl io::Write, value: f64) -> Result<(), LocalFileQueryError> {
    let mut buffer = [0u8; FLOAT8_TEXT_BYTES];
    output
        .write_all(float8_text(value, &mut buffer).as_bytes())
        .map_err(LocalFileQueryError::Output)
}

/// Proleptic Gregorian (year, month, day) of a count of days since
/// 1970-01-01 (H. Hinnant's `civil_from_days`).
pub fn civil_from_days(days: i32) -> (i64, u32, u32) {
    civil_from_days_i64(i64::from(days))
}

fn civil_from_days_i64(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// PostgreSQL `date` text output (ISO, `YYYY-MM-DD`, with ` BC` for years
/// before 1 AD).
#[cfg(feature = "cudf-request")]
fn write_date(output: &mut impl io::Write, days: i32) -> Result<(), LocalFileQueryError> {
    let (year, month, day) = civil_from_days(days);
    if year > 0 {
        write!(output, "{year:04}-{month:02}-{day:02}")
    } else {
        write!(output, "{:04}-{month:02}-{day:02} BC", 1 - year)
    }
    .map_err(LocalFileQueryError::Output)
}

/// PostgreSQL `timestamp` text output (ISO, `YYYY-MM-DD HH:MM:SS` with the
/// fraction's trailing zeros dropped, and ` BC` for years before 1 AD).
pub fn timestamp_text(count: i64, unit: cugeo_geometry_plan::TimeUnit) -> String {
    let per_second: i64 = match unit {
        cugeo_geometry_plan::TimeUnit::Millisecond => 1_000,
        cugeo_geometry_plan::TimeUnit::Microsecond => 1_000_000,
    };
    let seconds = count.div_euclid(per_second);
    let fraction = count.rem_euclid(per_second);
    let days = seconds.div_euclid(86_400);
    let of_day = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days_i64(days);
    let mut text = if year > 0 {
        format!("{year:04}-{month:02}-{day:02}")
    } else {
        format!("{:04}-{month:02}-{day:02}", 1 - year)
    };
    text.push_str(&format!(
        " {:02}:{:02}:{:02}",
        of_day / 3_600,
        of_day % 3_600 / 60,
        of_day % 60
    ));
    if fraction != 0 {
        let micros = if per_second == 1_000 {
            fraction * 1_000
        } else {
            fraction
        };
        let digits = format!("{micros:06}");
        text.push('.');
        text.push_str(digits.trim_end_matches('0'));
    }
    if year <= 0 {
        text.push_str(" BC");
    }
    text
}

#[cfg(feature = "cudf-request")]
fn write_timestamp(
    output: &mut impl io::Write,
    count: i64,
    unit: cugeo_geometry_plan::TimeUnit,
) -> Result<(), LocalFileQueryError> {
    output
        .write_all(timestamp_text(count, unit).as_bytes())
        .map_err(LocalFileQueryError::Output)
}

/// PostgreSQL's bytea hex output (`\x` and two lowercase digits per byte),
/// with its backslash escaped like any TSV text.
#[cfg(feature = "cudf-request")]
fn write_bytea_hex(output: &mut impl io::Write, value: &[u8]) -> Result<(), LocalFileQueryError> {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = Vec::with_capacity(3 + 2 * value.len());
    text.extend_from_slice(b"\\\\x");
    for byte in value {
        text.push(DIGITS[usize::from(byte >> 4)]);
        text.push(DIGITS[usize::from(byte & 0x0f)]);
    }
    output.write_all(&text).map_err(LocalFileQueryError::Output)
}

/// PostgreSQL's geometry text: the EWKB bytes as upper-case hex
/// (`geometry_out`).
#[cfg(feature = "cudf-request")]
fn write_geometry_hex(
    output: &mut impl io::Write,
    value: &[u8],
) -> Result<(), LocalFileQueryError> {
    const DIGITS: &[u8; 16] = b"0123456789ABCDEF";
    let mut text = Vec::with_capacity(2 * value.len());
    for byte in value {
        text.push(DIGITS[usize::from(byte >> 4)]);
        text.push(DIGITS[usize::from(byte & 0x0f)]);
    }
    output.write_all(&text).map_err(LocalFileQueryError::Output)
}

#[cfg(feature = "cudf-request")]
fn write_escaped(output: &mut impl io::Write, value: &str) -> Result<(), LocalFileQueryError> {
    for byte in value.as_bytes() {
        match byte {
            b'\\' => output.write_all(b"\\\\"),
            b'\t' => output.write_all(b"\\t"),
            b'\n' => output.write_all(b"\\n"),
            b'\r' => output.write_all(b"\\r"),
            byte => output.write_all(&[*byte]),
        }
        .map_err(LocalFileQueryError::Output)?;
    }
    Ok(())
}

#[cfg(test)]
mod geometry_output_tests {
    use super::{geometry_output, GeometryOutputError as Error};
    use cugeo_geometry_plan::{DataType, Family, Field, FieldId, GeometryType, ValueType};

    fn field(name: &str, data: DataType) -> Field {
        Field {
            id: FieldId(0),
            name: name.into(),
            value_type: ValueType {
                data,
                nullable: true,
            },
        }
    }

    fn geometry(name: &str) -> Field {
        field(
            name,
            DataType::Geometry(GeometryType::planar([Family::Point])),
        )
    }

    #[test]
    fn inference_uses_only_canonical_geometry() {
        let fields = [
            field("geometry", DataType::Binary),
            geometry("shape"),
            field(
                "g",
                DataType::Geography(GeometryType::planar([Family::Point])),
            ),
        ];
        assert_eq!(geometry_output(&fields, None), Ok(1));
        assert_eq!(geometry_output(&fields, Some("shape")), Ok(1));
        assert_eq!(geometry_output(&[], None), Err(Error::Inference));
        assert_eq!(geometry_output(&fields[..1], None), Err(Error::Inference));
        assert_eq!(geometry_output(&fields[2..], None), Err(Error::Inference));
        assert_eq!(
            geometry_output(&fields, Some("geometry")),
            Err(Error::NotGeometry)
        );
        assert_eq!(geometry_output(&fields, Some("g")), Err(Error::NotGeometry));
    }

    #[test]
    fn explicit_labels_resolve_exactly_and_preserve_ambiguity() {
        let fields = [geometry("west"), geometry("east")];
        assert_eq!(geometry_output(&fields, None), Err(Error::Inference));
        assert_eq!(geometry_output(&fields, Some("east")), Ok(1));
        assert_eq!(geometry_output(&fields, Some("WEST")), Err(Error::Missing));
        assert_eq!(geometry_output(&fields, Some("")), Err(Error::Missing));
        let duplicate = [geometry("g"), field("g", DataType::Binary)];
        assert_eq!(
            geometry_output(&duplicate, Some("g")),
            Err(Error::Ambiguous)
        );
        assert_eq!(geometry_output(&duplicate, None), Ok(0));
        let duplicate = [geometry("g"), geometry("g")];
        assert_eq!(geometry_output(&duplicate, None), Err(Error::Inference));
        assert_eq!(
            geometry_output(&duplicate, Some("g")),
            Err(Error::Ambiguous)
        );
    }
}
