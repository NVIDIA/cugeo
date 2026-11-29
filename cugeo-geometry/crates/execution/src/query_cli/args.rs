// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[cfg(feature = "cudf-request")]
pub(super) fn parse_digest(value: &str) -> Result<CugeoGeometryCudfDigest256, LocalFileQueryError> {
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(LocalFileQueryError::InvalidDigest(
            "must be exactly 64 hexadecimal digits",
        ));
    }
    let mut bytes = [0; 32];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
            .map_err(|_| LocalFileQueryError::InvalidDigest("contains invalid hexadecimal"))?;
    }
    Ok(CugeoGeometryCudfDigest256 { bytes })
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ParseOutcome {
    Help,
    Run(QueryCliConfig),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CliArgumentError(String);

impl CliArgumentError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for CliArgumentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for CliArgumentError {}

#[derive(Debug)]
pub enum LoadQueryError {
    ReadSql {
        path: PathBuf,
        source: std::io::Error,
    },
    EmptySql {
        path: PathBuf,
    },
}

impl fmt::Display for LoadQueryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReadSql { path, source } => {
                write!(
                    formatter,
                    "cannot read SQL file {}: {source}",
                    path.display()
                )
            }
            Self::EmptySql { path } => {
                write!(formatter, "SQL file {} is empty", path.display())
            }
        }
    }
}

impl std::error::Error for LoadQueryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ReadSql { source, .. } => Some(source),
            Self::EmptySql { .. } => None,
        }
    }
}

/// # Errors
/// Returns `CliArgumentError` for unknown, missing, repeated, malformed or
/// incompatible options and invalid source mappings.
pub fn parse_args<I, T>(args: I) -> Result<ParseOutcome, CliArgumentError>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString>,
{
    let args: Vec<OsString> = args.into_iter().map(Into::into).collect();
    if args.len() == 1 && args[0] == "--help" {
        return Ok(ParseOutcome::Help);
    }
    if args.iter().any(|argument| argument == "--help") {
        return Err(CliArgumentError::new(
            "--help cannot be combined with query arguments",
        ));
    }

    let mut sql_path = None;
    let mut file_catalog = LocalFileCatalog::new();
    let mut select = SelectOptions::default();
    let mut unique_keys = UniqueKeys::new();
    let mut device_memory_limit_bytes = 0;
    let mut device_reserve = None;
    #[cfg(feature = "test-device-allocator")]
    let mut device_allocator_library = None;
    let mut position = 0;
    while position < args.len() {
        let option = args[position]
            .to_str()
            .ok_or_else(|| CliArgumentError::new("option names must be valid UTF-8"))?;
        position += 1;

        match option {
            "--sql" => {
                if sql_path.is_some() {
                    return Err(CliArgumentError::new("--sql may be specified only once"));
                }
                let value = required_value(&args, &mut position, "--sql")?;
                if Path::new(value).as_os_str().is_empty() {
                    return Err(CliArgumentError::new("--sql requires a non-empty path"));
                }
                sql_path = Some(PathBuf::from(value));
            }
            "--table" => {
                let value = required_value(&args, &mut position, "--table")?;
                let value = value.to_str().ok_or_else(|| {
                    CliArgumentError::new("--table RELATION=PATH must be valid UTF-8")
                })?;
                let (name, path) = parse_table_mapping(value)?;
                file_catalog
                    .insert_file(name, path)
                    .map_err(|error| CliArgumentError::new(error.to_string()))?;
            }
            "--filegdb" | "--kml" | "--geopackage" | "--osm-pbf" => {
                let mapping = required_value(&args, &mut position, option)?;
                let mapping = mapping.to_str().ok_or_else(|| {
                    CliArgumentError::new("layer source RELATION=PATH must be valid UTF-8")
                })?;
                let (name, path) = parse_table_mapping(mapping)?;
                let layer = required_value(&args, &mut position, option)?;
                let layer = layer.to_str().ok_or_else(|| {
                    CliArgumentError::new("layer source LAYER must be valid UTF-8")
                })?;
                file_catalog
                    .insert_file_source(
                        "public",
                        name,
                        crate::source::FileSource {
                            path: path.to_owned(),
                            format: Some(option.trim_start_matches("--").replace('-', "_")),
                            options: [("layer".into(), serde_json::Value::String(layer.into()))]
                                .into_iter()
                                .collect(),
                        },
                    )
                    .map_err(|error| CliArgumentError::new(error.to_string()))?;
            }
            "--csv" => {
                let value = required_value(&args, &mut position, "--csv")?;
                let value = value.to_str().ok_or_else(|| {
                    CliArgumentError::new("--csv RELATION=PATH must be valid UTF-8")
                })?;
                let (name, path) = parse_table_mapping(value)?;
                let geometry = required_value(&args, &mut position, "--csv")?;
                let geometry = geometry
                    .to_str()
                    .ok_or_else(|| CliArgumentError::new("--csv GEOMETRY must be valid UTF-8"))?;
                file_catalog
                    .insert_csv(name, path, parse_csv_geometry(geometry)?)
                    .map_err(|error| CliArgumentError::new(error.to_string()))?;
            }
            "--force-generic" => select.fusion = Fusion::Disabled,
            "--device-memory-limit" => {
                let value = required_value(&args, &mut position, "--device-memory-limit")?;
                device_memory_limit_bytes = value
                    .to_str()
                    .and_then(parse_byte_size)
                    .filter(|bytes| *bytes >= 1 << 30)
                    .ok_or_else(|| {
                        CliArgumentError::new(
                            "--device-memory-limit expects a size of at least 1 GiB, for example 4GiB",
                        )
                    })?;
            }
            "--device-reserve" => {
                if device_reserve.is_some() {
                    return Err(CliArgumentError::new(
                        "--device-reserve may be specified only once",
                    ));
                }
                let value = required_value(&args, &mut position, "--device-reserve")?;
                device_reserve = Some(value.to_str().and_then(parse_device_reserve).ok_or_else(
                    || {
                        CliArgumentError::new(
                            "--device-reserve expects a nonzero size, for example 8GiB, or limit",
                        )
                    },
                )?);
            }
            #[cfg(feature = "test-device-allocator")]
            "--device-allocator-library" => {
                let value = required_value(&args, &mut position, "--device-allocator-library")?;
                if value.is_empty() {
                    return Err(CliArgumentError::new(
                        "--device-allocator-library requires a non-empty path",
                    ));
                }
                device_allocator_library = Some(PathBuf::from(value));
            }
            "--unique-key" => {
                let value = required_value(&args, &mut position, "--unique-key")?;
                let value = value.to_str().ok_or_else(|| {
                    CliArgumentError::new("--unique-key RELATION.COLUMN must be valid UTF-8")
                })?;
                let Some((relation, column)) = value
                    .rsplit_once('.')
                    .filter(|(relation, column)| !relation.is_empty() && !column.is_empty())
                else {
                    return Err(CliArgumentError::new(
                        "--unique-key expects RELATION.COLUMN, for example trip.t_tripkey",
                    ));
                };
                unique_keys.insert((relation.to_owned(), column.to_ascii_lowercase()));
            }
            _ if option.starts_with('-') => {
                return Err(CliArgumentError::new(format!("unknown option {option:?}")));
            }
            _ => {
                return Err(CliArgumentError::new(format!(
                    "unexpected positional argument {option:?}"
                )));
            }
        }
    }

    let sql_path =
        sql_path.ok_or_else(|| CliArgumentError::new("required option --sql is missing"))?;

    for (relation, _) in &unique_keys {
        let mapped = crate::source::FileRelation::new(relation.as_str())
            .ok()
            .is_some_and(|relation| file_catalog.get(&relation).is_some());
        if !mapped {
            return Err(CliArgumentError::new(format!(
                "--unique-key names relation {relation:?}, which no source mapping maps"
            )));
        }
    }

    Ok(ParseOutcome::Run(QueryCliConfig {
        sql_path,
        file_catalog,
        select,
        unique_keys,
        device_memory_limit_bytes,
        device_reserve,
        #[cfg(feature = "test-device-allocator")]
        device_allocator_library,
    }))
}

/// `--device-reserve`'s value: a nonzero size, or `limit`.
fn parse_device_reserve(text: &str) -> Option<DeviceReserveRequest> {
    if text == "limit" {
        return Some(DeviceReserveRequest::Limit);
    }
    parse_byte_size(text)
        .filter(|bytes| *bytes != 0)
        .map(DeviceReserveRequest::Bytes)
}

/// Bytes in `text`: an integer with an optional binary unit (K, M, G or T,
/// optionally followed by `iB`, or B for bytes).
fn parse_byte_size(text: &str) -> Option<u64> {
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    let (number, unit) = text.split_at(digits);
    let shift = match unit {
        "" | "B" => 0,
        "K" | "KiB" => 10,
        "M" | "MiB" => 20,
        "G" | "GiB" => 30,
        "T" | "TiB" => 40,
        _ => return None,
    };
    number.parse::<u64>().ok()?.checked_mul(1 << shift)
}

/// # Errors
/// Returns `ReadSql` for unreadable/non-UTF-8 SQL files or `EmptySql` for whitespace-only input.
pub fn load_request(config: QueryCliConfig) -> Result<LocalFileQueryRequest, LoadQueryError> {
    let sql =
        std::fs::read_to_string(&config.sql_path).map_err(|source| LoadQueryError::ReadSql {
            path: config.sql_path.clone(),
            source,
        })?;
    if sql.trim().is_empty() {
        return Err(LoadQueryError::EmptySql {
            path: config.sql_path,
        });
    }
    Ok(LocalFileQueryRequest {
        sql,
        sql_path: config.sql_path,
        file_catalog: config.file_catalog,
    })
}

fn required_value<'a>(
    args: &'a [OsString],
    position: &mut usize,
    option: &str,
) -> Result<&'a std::ffi::OsStr, CliArgumentError> {
    let value = args
        .get(*position)
        .ok_or_else(|| CliArgumentError::new(format!("{option} requires a value")))?;
    if value.to_string_lossy().starts_with("--") {
        return Err(CliArgumentError::new(format!("{option} requires a value")));
    }
    *position += 1;
    Ok(value)
}

/// `none`, `point:X,Y`, `wkt:COLUMN` or `hexwkb:COLUMN`, then an optional
/// `@SRID`. The suffix after the last `@` is an SRID only when it is all
/// digits, so a column named `a@b` needs no escaping. The CLI accepts only
/// source declaration SRID 0. SQL may override it with a literal requested SRID.
fn parse_csv_geometry(value: &str) -> Result<CsvSourceOptions, CliArgumentError> {
    let invalid = || {
        CliArgumentError::new(format!(
            "--csv GEOMETRY {value:?} is not none, point:X,Y, wkt:COLUMN or hexwkb:COLUMN (with an optional @0)"
        ))
    };
    let (spec, srid) = match value.rsplit_once('@') {
        Some((spec, srid))
            if !srid.is_empty() && srid.bytes().all(|byte| byte.is_ascii_digit()) =>
        {
            (spec, srid)
        }
        _ => (value, "0"),
    };
    if srid.bytes().any(|byte| byte != b'0') {
        return Err(CliArgumentError::new(format!(
            "--csv GEOMETRY {value:?} declares SRID {srid}, but the CLI accepts only source declaration SRID 0; declare the geometry without @SRID (or with @0)"
        )));
    }
    let geometry = match spec.split_once(':') {
        None if spec == "none" => CsvGeometry::None,
        Some(("point", columns)) => {
            let (x, y) = columns.split_once(',').ok_or_else(invalid)?;
            if y.contains(',') {
                return Err(CliArgumentError::new(format!(
                    "--csv GEOMETRY {value:?} names three ordinates; CSV points are XY only (Z is not supported)"
                )));
            }
            CsvGeometry::PointXy {
                x: x.to_owned(),
                y: y.to_owned(),
            }
        }
        Some(("wkt", column)) => CsvGeometry::Wkt {
            column: column.to_owned(),
        },
        Some(("hexwkb", column)) => CsvGeometry::HexWkb {
            column: column.to_owned(),
        },
        _ => return Err(invalid()),
    };
    Ok(CsvSourceOptions::new(geometry, 0))
}

fn parse_table_mapping(value: &str) -> Result<(String, PathBuf), CliArgumentError> {
    let (name, path) = value.split_once('=').ok_or_else(|| {
        CliArgumentError::new("--table expects RELATION=PATH, for example trip=/data/trip")
    })?;
    if !is_simple_identifier(name) {
        return Err(CliArgumentError::new(format!(
            "invalid relation name {name:?}; use a simple SQL identifier"
        )));
    }
    if path.trim().is_empty() {
        return Err(CliArgumentError::new(format!(
            "relation {name:?} has an empty local path"
        )));
    }
    Ok((name.to_ascii_lowercase(), PathBuf::from(path)))
}

fn is_simple_identifier(name: &str) -> bool {
    let mut characters = name.chars();
    matches!(characters.next(), Some('a'..='z' | 'A'..='Z' | '_'))
        && characters
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '_' | '$'))
}
