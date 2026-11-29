// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rust's table descriptor validators (`validate_table_metadata`,
//! `validate_provider_spatial_table_metadata`) against cugeo-geometry-cudf's native
//! preflight (`backends/cudf/src/table_validation.cpp`, compiled by
//! `build.rs`) over one case table. Callers decide on the status, so for
//! every descriptor both must report the same one: each single-fault case
//! breaks one pointer, count, width, extent, overflow, header, identity or
//! type rule of a valid descriptor (api.h), and each multi-fault case pins
//! the status of the fault the shared check order meets first. Every case
//! asserts the expected status on both sides; the run reports every
//! disagreement at once.
//!
//! The Rust validators take trusted copies of what the descriptor names
//! beside it; this harness passes the spans and arrays the descriptor
//! addresses where it addresses readable memory, as an adapter that built the
//! descriptor from its own buffers does. Neither validator reads a value,
//! offsets, chars or validity buffer, so those pointers may be dangling.

use cugeo_geometry_cases::{native_provider_spatial_table_preflight, native_table_preflight};
use cugeo_geometry_execution::data::c_abi::*;
use cugeo_geometry_plan::ValueType;
use sha2::{Digest, Sha256};
use std::ffi::c_void;
use std::ptr;

static INPUT: &[u8] = b"input";
static ROWS: &[u8] = b"rows";
static VALUE: &[u8] = b"value";
static TEXT: &[u8] = b"text";
static GEOMETRY: &[u8] = b"geometry";
static NOT_UTF8: &[u8] = &[0xff];
static REJECTION: &[u8] = b"invalid WKB row 1: ring not closed";
static LONGEST_NAME: [u8; CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize] =
    [b'n'; CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize];
static OVERLONG_NAME: [u8; CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize + 1] =
    [b'n'; CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES as usize + 1];

const ROW_COUNT: u64 = 2;

#[test]
fn wkb_source_declarations_are_checked_by_both_import_validators() {
    let columns = [
        CugeoGeometryCudfColumnDesc {
            logical_type: CUGEO_GEOMETRY_CUDF_TYPE_BINARY,
            type_digest: type_digest(&ValueType::binary(false)),
            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL,
            ..text_column(1, 4)
        },
        int64_column(2),
    ];
    let table = table_of(&columns);
    type Edit = fn(&mut CugeoGeometryCudfProviderWkbDeclarationDesc);
    let cases: &[(&str, i32, Edit)] = &[
        (
            "declared Polygon on Binary",
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            |_| {},
        ),
        ("unknown field", CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, |d| {
            d.field_id = 99
        }),
        ("non-Binary field", CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, |d| {
            d.field_id = 2
        }),
        ("zero mask", CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, |d| {
            d.declared_family_mask = 0
        }),
        ("unknown family", CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, |d| {
            d.declared_family_mask = 1 << 31
        }),
        ("reserved", CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, |d| {
            d.reserved[1] = 1
        }),
        ("wrong size", CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, |d| {
            d.struct_size -= 1
        }),
    ];
    let check = |label: &str,
                 expected,
                 declarations: &[CugeoGeometryCudfProviderWkbDeclarationDesc],
                 edit: fn(&mut CugeoGeometryCudfProviderSpatialTableDesc)| {
        let mut provider = CugeoGeometryCudfProviderSpatialTableDesc {
            table: &table,
            wkb_declaration_count: declarations.len() as u64,
            wkb_declarations: declarations.as_ptr(),
            ..CugeoGeometryCudfProviderSpatialTableDesc::new()
        };
        edit(&mut provider);
        let rust = status(validate_provider_spatial_table_metadata(
            &provider,
            &table,
            &columns,
            INPUT,
            ROWS,
            &[TEXT, VALUE],
            &[None, None],
            &[],
            &[],
            &[],
            &[],
            declarations,
        ));
        // SAFETY: dereferenceable arrays are live; invalid declaration
        // spans fail alignment/count checks before a record is read.
        let native = unsafe { native_provider_spatial_table_preflight(&provider) };
        assert_eq!(
            (rust, native.0),
            (expected, expected),
            "{label}: {native:?}"
        );
    };
    let valid = CugeoGeometryCudfProviderWkbDeclarationDesc {
        field_id: 1,
        declared_family_mask: CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
        ..CugeoGeometryCudfProviderWkbDeclarationDesc::new()
    };
    for (label, expected, edit) in cases {
        let mut descriptor = valid;
        edit(&mut descriptor);
        check(label, *expected, &[descriptor], |_| {});
    }
    check(
        "duplicate",
        CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD,
        &[valid, valid],
        |_| {},
    );
    check(
        "null declaration pointer",
        CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
        &[valid],
        |p| p.wkb_declarations = ptr::null(),
    );
    check(
        "unaligned declaration pointer",
        CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        &[valid],
        |p| {
            p.wkb_declarations = 1usize as *const CugeoGeometryCudfProviderWkbDeclarationDesc;
        },
    );
    check(
        "declaration extent",
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
        &[valid],
        |p| {
            p.wkb_declaration_count = u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) + 1;
        },
    );
    check(
        "pointer without count",
        CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
        &[valid],
        |p| {
            p.wkb_declaration_count = 0;
        },
    );
}

/// A case row: its name, the status both validators must report and the
/// edit that makes the descriptor of the case from a valid one.
type Case<T> = (&'static str, i32, fn(&mut T));
/// A case row that edits the column at the given index.
type ColumnCase = (
    &'static str,
    i32,
    usize,
    fn(&mut CugeoGeometryCudfColumnDesc),
);

fn type_digest(value: &ValueType) -> CugeoGeometryCudfDigest256 {
    type_digest_in_domain("spatial-execution/value-type", value)
}

fn type_digest_in_domain(domain: &'static str, value: &ValueType) -> CugeoGeometryCudfDigest256 {
    #[derive(serde::Serialize)]
    struct Envelope<'a> {
        domain: &'static str,
        value: &'a ValueType,
    }
    let encoded = serde_json::to_vec(&Envelope { domain, value }).unwrap();
    CugeoGeometryCudfDigest256 {
        bytes: Sha256::digest(encoded).into(),
    }
}

fn span(bytes: &'static [u8]) -> CugeoGeometryCudfBytes {
    CugeoGeometryCudfBytes {
        data: bytes.as_ptr(),
        size: bytes.len() as u64,
    }
}

fn digest(byte: u8) -> CugeoGeometryCudfDigest256 {
    CugeoGeometryCudfDigest256 { bytes: [byte; 32] }
}

fn cuda_access() -> CugeoGeometryCudfCudaAccess {
    CugeoGeometryCudfCudaAccess {
        device_ordinal: 0,
        producer_kind: CUGEO_GEOMETRY_CUDF_PRODUCER_READY,
        cuda_context: 1,
        producer_handle: 0,
        context_identity: CugeoGeometryCudfIdentity::new(20, 21),
        producer_identity: CugeoGeometryCudfIdentity::ZERO,
        ..CugeoGeometryCudfCudaAccess::new()
    }
}

/// A host Int64 column `VALUE` of `ROW_COUNT` rows.
fn int64_column(field_id: u32) -> CugeoGeometryCudfColumnDesc {
    CugeoGeometryCudfColumnDesc {
        field_id,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type_digest: type_digest(&ValueType::int64(false)),
        nullable: 0,
        residency: CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        field_name: span(VALUE),
        row_count: ROW_COUNT,
        values: ptr::dangling::<i64>().cast(),
        values_bytes: ROW_COUNT * 8,
        validity: CugeoGeometryCudfValidityDesc {
            encoding: CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID,
            ..CugeoGeometryCudfValidityDesc::new()
        },
        column_version: CugeoGeometryCudfIdentity::new(10, u64::from(field_id)),
        column_owner: CugeoGeometryCudfIdentity::new(11, u64::from(field_id)),
        ..CugeoGeometryCudfColumnDesc::new()
    }
}

/// A host Text column `TEXT` of `ROW_COUNT` rows with offsets `width` bytes
/// each.
fn text_column(field_id: u32, width: u32) -> CugeoGeometryCudfColumnDesc {
    CugeoGeometryCudfColumnDesc {
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
        type_digest: type_digest(&ValueType::text(false)),
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT,
        field_name: span(TEXT),
        values: ptr::null(),
        values_bytes: 0,
        text_offset_width: width,
        text_offsets: if width == 4 {
            ptr::dangling::<i32>().cast()
        } else {
            ptr::dangling::<i64>().cast()
        },
        text_offsets_bytes: (ROW_COUNT + 1) * u64::from(width),
        text_chars: ptr::dangling(),
        text_chars_bytes: 3,
        ..int64_column(field_id)
    }
}

/// A nullable host Int64 column whose bitmask validity starts at
/// `bit_offset`.
fn bitmask_column(field_id: u32, bit_offset: u64, byte_length: u64) -> CugeoGeometryCudfColumnDesc {
    let mut column = int64_column(field_id);
    column.nullable = 1;
    column.type_digest = type_digest(&ValueType::int64(true));
    column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
    column.validity.data = ptr::dangling();
    column.validity.byte_length = byte_length;
    column.validity.bit_offset = bit_offset;
    column
}

/// `count` host Int64 columns, field ids 1 to `count`, each named with
/// `CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES` bytes.
fn longest_names(count: u32) -> Vec<CugeoGeometryCudfColumnDesc> {
    (1..=count)
        .map(|field_id| CugeoGeometryCudfColumnDesc {
            field_name: span(&LONGEST_NAME),
            ..int64_column(field_id)
        })
        .collect()
}

fn table_of(columns: &[CugeoGeometryCudfColumnDesc]) -> CugeoGeometryCudfTableDesc {
    CugeoGeometryCudfTableDesc {
        input_id: span(INPUT),
        row_domain_name: span(ROWS),
        row_count: ROW_COUNT,
        column_count: columns.len() as u64,
        columns: if columns.is_empty() {
            ptr::null()
        } else {
            columns.as_ptr()
        },
        table_version: CugeoGeometryCudfIdentity::new(1, 2),
        table_owner: CugeoGeometryCudfIdentity::new(3, 4),
        row_domain_version: CugeoGeometryCudfIdentity::new(5, 6),
        row_domain_owner: CugeoGeometryCudfIdentity::new(7, 8),
        ..CugeoGeometryCudfTableDesc::new()
    }
}

fn status(result: Result<(), CAbiError>) -> i32 {
    result.map_or_else(
        |error| error.code() as i32,
        |()| CUGEO_GEOMETRY_CUDF_SUCCESS,
    )
}

/// The bytes `span` names when it names readable bytes; empty otherwise.
///
/// # Safety
///
/// A span with data and a nonzero size addresses that many readable bytes.
unsafe fn named(span: CugeoGeometryCudfBytes) -> &'static [u8] {
    if span.data.is_null() || span.size == 0 {
        return &[];
    }
    std::slice::from_raw_parts(span.data, span.size as usize)
}

/// `geometry` carrying rejected rows: a mask of every row (never read by the
/// preflight), a status and a message.
fn rejected(geometry: &mut CugeoGeometryCudfProviderGeometrySidecarDesc) {
    geometry.rejected = ptr::NonNull::<u8>::dangling().as_ptr();
    geometry.rejected_bytes = ROW_COUNT;
    geometry.rejection_status = CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
    geometry.rejection_message = span(REJECTION);
}

/// The records `pointer` and `count` address when they lie within `owned`,
/// which `pointer` points into; `owned` otherwise.
fn addressed<T>(pointer: *const T, count: u64, owned: &[T]) -> &[T] {
    if !pointer.is_null() && ptr::eq(pointer, owned.as_ptr()) && count <= owned.len() as u64 {
        &owned[..count as usize]
    } else {
        owned
    }
}

/// What a descriptor's owner hands the Rust validator beside one table.
struct Trusted<'a> {
    columns: &'a [CugeoGeometryCudfColumnDesc],
    names: Vec<&'static [u8]>,
    cuda: Vec<Option<&'a CugeoGeometryCudfCudaAccess>>,
}

/// # Safety
///
/// Every span and CUDA access pointer in `columns` addresses readable memory
/// or is null.
unsafe fn trusted_columns(columns: &[CugeoGeometryCudfColumnDesc]) -> Trusted<'_> {
    Trusted {
        columns,
        names: columns
            .iter()
            .map(|column| named(column.field_name))
            .collect(),
        cuda: columns.iter().map(|column| column.cuda.as_ref()).collect(),
    }
}

/// What a provider case's owner holds beside its geometries: the base table
/// it names when `table` is null, the base table's column array and the CUDA
/// access record it names when a geometry's is null.
struct ProviderBase<'a> {
    table: &'a CugeoGeometryCudfTableDesc,
    columns: &'a [CugeoGeometryCudfColumnDesc],
    cuda: &'a CugeoGeometryCudfCudaAccess,
}

#[derive(Default)]
struct Outcomes {
    disagreements: Vec<String>,
    cases: usize,
}

impl Outcomes {
    fn record(&mut self, case: &str, expected: i32, rust: i32, native: (i32, String)) {
        self.cases += 1;
        let (native, message) = native;
        if rust != expected || native != expected {
            self.disagreements.push(format!(
                "{case}: expected {expected}, Rust {rust}, native {native} ({message})"
            ));
        }
    }

    /// Runs both validators over `table`, whose column array lies in `owned`.
    fn table(
        &mut self,
        case: &str,
        expected: i32,
        table: &CugeoGeometryCudfTableDesc,
        owned: &[CugeoGeometryCudfColumnDesc],
    ) {
        // SAFETY: every case builds its spans, arrays and CUDA pointers from
        // statics, `owned` or values that outlive this call.
        let (rust, native) = unsafe {
            let trusted = trusted_columns(addressed(table.columns, table.column_count, owned));
            (
                status(validate_table_metadata(
                    table,
                    trusted.columns,
                    named(table.input_id),
                    named(table.row_domain_name),
                    &trusted.names,
                    &trusted.cuda,
                )),
                native_table_preflight(table),
            )
        };
        self.record(case, expected, rust, native);
    }

    /// Runs `table` with `edit` applied to a copy of `columns[at]`.
    fn column(
        &mut self,
        case: &str,
        expected: i32,
        columns: &[CugeoGeometryCudfColumnDesc],
        at: usize,
        edit: impl FnOnce(&mut CugeoGeometryCudfColumnDesc),
    ) {
        let mut columns = columns.to_vec();
        edit(&mut columns[at]);
        self.table(case, expected, &table_of(&columns), &columns);
    }

    /// Runs both validators over `provider`, whose geometry array lies in
    /// `geometries`.
    fn provider(
        &mut self,
        case: &str,
        expected: i32,
        provider: &CugeoGeometryCudfProviderSpatialTableDesc,
        base: &ProviderBase,
        geometries: &[CugeoGeometryCudfProviderGeometrySidecarDesc],
    ) {
        // SAFETY: as in `table`.
        let (rust, native) = unsafe {
            let table = provider.table.as_ref().unwrap_or(base.table);
            let trusted =
                trusted_columns(addressed(table.columns, table.column_count, base.columns));
            let geometries = addressed(provider.geometries, provider.geometry_count, geometries);
            let geometry_names: Vec<&[u8]> = geometries
                .iter()
                .map(|geometry| named(geometry.field_name))
                .collect();
            let geometry_cuda: Vec<&CugeoGeometryCudfCudaAccess> = geometries
                .iter()
                .map(|geometry| geometry.cuda.as_ref().unwrap_or(base.cuda))
                .collect();
            let rejection_messages: Vec<&[u8]> = geometries
                .iter()
                .map(|geometry| named(geometry.rejection_message))
                .collect();
            (
                status(validate_provider_spatial_table_metadata(
                    provider,
                    table,
                    trusted.columns,
                    named(table.input_id),
                    named(table.row_domain_name),
                    &trusted.names,
                    &trusted.cuda,
                    geometries,
                    &geometry_names,
                    &geometry_cuda,
                    &rejection_messages,
                    &[],
                )),
                native_provider_spatial_table_preflight(provider),
            )
        };
        self.record(case, expected, rust, native);
    }

    fn assert_agree(self) {
        assert!(self.cases > 0, "the case table ran no case");
        assert!(
            self.disagreements.is_empty(),
            "{} of {} cases disagree:\n{}",
            self.disagreements.len(),
            self.cases,
            self.disagreements.join("\n")
        );
    }
}

#[test]
fn rust_and_native_table_preflight_agree_on_every_case() {
    let cuda = cuda_access();
    let base = [int64_column(1), text_column(2, 4), text_column(3, 8)];
    let mut on = Outcomes::default();

    on.table(
        "valid table",
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        &table_of(&base),
        &base,
    );
    on.table(
        "valid table without columns",
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        &table_of(&[]),
        &[],
    );
    let mut most_rows = table_of(&[]);
    most_rows.row_count = CUGEO_GEOMETRY_CUDF_MAX_ROWS;
    on.table(
        "table rows at CUGEO_GEOMETRY_CUDF_MAX_ROWS",
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        &most_rows,
        &[],
    );

    // Table header, counts, names, identities and column array.
    let table = |edit: fn(&mut CugeoGeometryCudfTableDesc)| {
        let mut table = table_of(&base);
        edit(&mut table);
        table
    };
    let table_cases: &[Case<CugeoGeometryCudfTableDesc>] = &[
        (
            "table struct size",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |t| t.struct_size -= 8,
        ),
        (
            "table struct size plus one",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |t| t.struct_size += 1,
        ),
        (
            "table reserved",
            CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
            |t| t.reserved[3] = 1,
        ),
        (
            "table rows above CUGEO_GEOMETRY_CUDF_MAX_ROWS",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            |t| t.row_count = CUGEO_GEOMETRY_CUDF_MAX_ROWS + 1,
        ),
        (
            "column count above the record ceiling",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            |t| t.column_count = u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) + 1,
        ),
        (
            "input id above the name ceiling",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            |t| t.input_id = span(&OVERLONG_NAME),
        ),
        (
            "input id at the name ceiling",
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            |t| t.input_id = span(&LONGEST_NAME),
        ),
        (
            "input id size without data",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |t| t.input_id.data = ptr::null(),
        ),
        (
            "input id data without size",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |t| t.input_id.size = 0,
        ),
        (
            "empty input id",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |t| {
                t.input_id = CugeoGeometryCudfBytes {
                    data: ptr::null(),
                    size: 0,
                }
            },
        ),
        (
            "input id not UTF-8",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |t| t.input_id = span(NOT_UTF8),
        ),
        (
            "row domain name above the name ceiling",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            |t| t.row_domain_name = span(&OVERLONG_NAME),
        ),
        (
            "row domain name size without data",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |t| t.row_domain_name.data = ptr::null(),
        ),
        (
            "empty row domain name",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |t| {
                t.row_domain_name = CugeoGeometryCudfBytes {
                    data: ptr::null(),
                    size: 0,
                }
            },
        ),
        (
            "row domain name not UTF-8",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |t| t.row_domain_name = span(NOT_UTF8),
        ),
        (
            "zero table version",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |t| t.table_version = CugeoGeometryCudfIdentity::ZERO,
        ),
        (
            "zero table owner",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |t| t.table_owner = CugeoGeometryCudfIdentity::ZERO,
        ),
        (
            "zero row domain version",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |t| t.row_domain_version = CugeoGeometryCudfIdentity::ZERO,
        ),
        (
            "zero row domain owner",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |t| t.row_domain_owner = CugeoGeometryCudfIdentity::ZERO,
        ),
        (
            "column count without a column array",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |t| t.columns = ptr::null(),
        ),
        (
            "column array without a column count",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |t| t.column_count = 0,
        ),
    ];
    for &(case, expected, edit) in table_cases {
        on.table(case, expected, &table(edit), &base);
    }

    // Column header, name, nullability and type.
    let column_cases: &[ColumnCase] = &[
        (
            "column struct size",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            0,
            |c| c.struct_size += 8,
        ),
        (
            "column struct size plus one",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            0,
            |c| c.struct_size += 1,
        ),
        (
            "column reserved",
            CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
            0,
            |c| c.reserved[0] = 1,
        ),
        (
            "field name above the name ceiling",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            0,
            |c| c.field_name = span(&OVERLONG_NAME),
        ),
        (
            "field name size without data",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            0,
            |c| c.field_name.data = ptr::null(),
        ),
        (
            "field name data without size",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            0,
            |c| c.field_name.size = 0,
        ),
        ("empty field name", CUGEO_GEOMETRY_CUDF_SUCCESS, 0, |c| {
            c.field_name = CugeoGeometryCudfBytes {
                data: ptr::null(),
                size: 0,
            }
        }),
        (
            "field name not UTF-8",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            0,
            |c| c.field_name = span(NOT_UTF8),
        ),
        (
            "column nullability 2",
            CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
            0,
            |c| c.nullable = 2,
        ),
        (
            "absent logical type",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            0,
            |c| c.logical_type = 0,
        ),
        (
            "unknown logical type",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            0,
            |c| c.logical_type = 99,
        ),
        (
            "decimal parameters on Int64",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            0,
            |c| c.decimal_precision = 5,
        ),
        (
            "time unit on Int64",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            0,
            |c| c.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
        ),
        (
            "zero type digest",
            CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
            0,
            |c| c.type_digest = CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ),
        (
            "retired value-type domain",
            CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
            0,
            |c| {
                c.type_digest = type_digest_in_domain(
                    "spatial-execution/value-type/v1",
                    &ValueType::int64(false),
                )
            },
        ),
        (
            "type digest of another type",
            CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
            0,
            |c| c.type_digest = type_digest(&ValueType::int64(true)),
        ),
        (
            "column rows other than the table's",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            0,
            |c| c.row_count = 1,
        ),
        (
            "Geometry in a table column",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            0,
            |c| {
                c.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
                c.values = ptr::null();
                c.values_bytes = 0;
            },
        ),
    ];
    for &(case, expected, at, edit) in column_cases {
        on.column(case, expected, &base, at, edit);
    }

    // Fixed-width buffers.
    let fixed_cases: &[Case<CugeoGeometryCudfColumnDesc>] = &[
        (
            "fixed-width column in a text layout",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            |c| c.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT,
        ),
        (
            "fixed-width column with an offset width",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            |c| c.text_offset_width = 8,
        ),
        (
            "fixed-width values size without data",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |c| c.values = ptr::null(),
        ),
        (
            "fixed-width values short of the rows",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |c| c.values_bytes = 8,
        ),
        (
            "fixed-width values past the rows",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |c| c.values_bytes = 24,
        ),
        (
            "stray offsets pointer on a fixed-width column",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |c| c.text_offsets = ptr::dangling::<i64>().cast(),
        ),
        (
            "stray offsets size on a fixed-width column",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |c| c.text_offsets_bytes = 8,
        ),
        (
            "stray chars pointer on a fixed-width column",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |c| c.text_chars = ptr::dangling(),
        ),
        (
            "stray chars size on a fixed-width column",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |c| c.text_chars_bytes = 1,
        ),
    ];
    for &(case, expected, edit) in fixed_cases {
        on.column(case, expected, &base, 0, edit);
    }

    // Offsets-and-chars buffers, Int32 (column 1) and Int64 (column 2).
    let text_cases: &[ColumnCase] = &[
        (
            "text column in the fixed-width layout",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            1,
            |c| c.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
        ),
        (
            "Binary layout on a text column",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            1,
            |c| c.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL,
        ),
        (
            "stray values pointer on a text column",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            1,
            |c| c.values = ptr::dangling::<i64>().cast(),
        ),
        (
            "stray values size on a text column",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            2,
            |c| c.values_bytes = 8,
        ),
        (
            "offset width 2",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            1,
            |c| c.text_offset_width = 2,
        ),
        (
            "offset width 0 on a text column",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            2,
            |c| c.text_offset_width = 0,
        ),
        (
            "Int64 offsets off their alignment",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            2,
            |c| c.text_offsets = ptr::dangling::<i32>().cast(),
        ),
        (
            "Int32 offsets off their alignment",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            1,
            |c| c.text_offsets = ptr::dangling::<u16>().cast(),
        ),
        (
            "offsets size without data",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            1,
            |c| c.text_offsets = ptr::null(),
        ),
        (
            "offsets short of rows + 1",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            2,
            |c| c.text_offsets_bytes = 16,
        ),
        (
            "Int64 extent under Int32 offsets",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            1,
            |c| c.text_offsets_bytes = (ROW_COUNT + 1) * 8,
        ),
        (
            "Int32 chars above INT32_MAX",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            1,
            |c| c.text_chars_bytes = i32::MAX as u64 + 1,
        ),
        (
            "Int32 chars at INT32_MAX",
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            1,
            |c| c.text_chars_bytes = i32::MAX as u64,
        ),
        (
            "Int64 chars above INT32_MAX",
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            2,
            |c| c.text_chars_bytes = i32::MAX as u64 + 1,
        ),
        (
            "chars size without data",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            2,
            |c| c.text_chars = ptr::null(),
        ),
        (
            "chars data without size",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            2,
            |c| c.text_chars_bytes = 0,
        ),
        (
            "Int64 chars wrapping the value extent",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            2,
            |c| c.text_chars_bytes = u64::MAX,
        ),
    ];
    for &(case, expected, at, edit) in text_cases {
        on.column(case, expected, &base, at, edit);
    }
    let mut binary = text_column(4, 8);
    binary.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
    binary.type_digest = type_digest(&ValueType::binary(false));
    binary.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
    on.column(
        "valid Binary column",
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        &[binary],
        0,
        |_| {},
    );
    on.column(
        "text layout on a Binary column",
        CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
        &[binary],
        0,
        |c| c.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT,
    );

    // Validity.
    let nullable = {
        let mut column = int64_column(1);
        column.nullable = 1;
        column.type_digest = type_digest(&ValueType::int64(true));
        column
    };
    let validity_cases: &[Case<CugeoGeometryCudfColumnDesc>] = &[
        (
            "validity struct size",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |c| c.validity.struct_size += 8,
        ),
        (
            "validity struct size plus one",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |c| c.validity.struct_size += 1,
        ),
        (
            "validity reserved0",
            CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
            |c| c.validity.reserved0 = 1,
        ),
        (
            "validity reserved",
            CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
            |c| c.validity.reserved[1] = 1,
        ),
        (
            "all-valid validity with data",
            CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
            |c| c.validity.data = ptr::dangling(),
        ),
        (
            "all-valid validity with a length",
            CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
            |c| c.validity.byte_length = 1,
        ),
        (
            "all-valid validity with a bit offset",
            CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
            |c| c.validity.bit_offset = 1,
        ),
        (
            "unknown validity encoding",
            CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
            |c| c.validity.encoding = 99,
        ),
        ("byte validity", CUGEO_GEOMETRY_CUDF_SUCCESS, |c| {
            c.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW;
            c.validity.data = ptr::dangling();
            c.validity.byte_length = ROW_COUNT;
        }),
        (
            "byte validity with a bit offset",
            CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
            |c| {
                c.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW;
                c.validity.data = ptr::dangling();
                c.validity.byte_length = ROW_COUNT;
                c.validity.bit_offset = 1;
            },
        ),
        (
            "byte validity short of the rows",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |c| {
                c.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW;
                c.validity.data = ptr::dangling();
                c.validity.byte_length = 1;
            },
        ),
        (
            "byte validity size without data",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |c| {
                c.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW;
                c.validity.byte_length = ROW_COUNT;
            },
        ),
        (
            "bitmask validity short of offset + rows",
            CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
            |c| {
                c.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
                c.validity.data = ptr::dangling();
                c.validity.byte_length = 1;
                c.validity.bit_offset = 7;
            },
        ),
        (
            "bitmask validity size without data",
            CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
            |c| {
                c.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
                c.validity.byte_length = 1;
            },
        ),
    ];
    for &(case, expected, edit) in validity_cases {
        on.column(case, expected, &[nullable], 0, edit);
    }
    on.column(
        "bitmask validity covering offset + rows",
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        &[bitmask_column(1, 7, 2)],
        0,
        |_| {},
    );
    on.column(
        "bitmask bit offset wrapping the bit extent",
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
        &[bitmask_column(1, u64::MAX - 1, u64::MAX)],
        0,
        |_| {},
    );
    on.column(
        "bitmask bit offset wrapping the byte extent",
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
        &[bitmask_column(1, u64::MAX - 7, u64::MAX)],
        0,
        |_| {},
    );
    on.column(
        "byte validity on a nonnullable column",
        CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
        &base,
        0,
        |c| {
            c.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW;
            c.validity.data = ptr::dangling();
            c.validity.byte_length = ROW_COUNT;
        },
    );

    // Identities and residency.
    let cuda_column = {
        let mut column = int64_column(1);
        column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
        column.storage_owner = ptr::dangling_mut::<CugeoGeometryCudfExternalOwner>();
        column.cuda = &cuda;
        column
    };
    let residency_cases: &[Case<CugeoGeometryCudfColumnDesc>] = &[
        ("valid CUDA column", CUGEO_GEOMETRY_CUDF_SUCCESS, |_| {}),
        (
            "zero column version",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |c| c.column_version = CugeoGeometryCudfIdentity::ZERO,
        ),
        (
            "zero column owner",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |c| c.column_owner = CugeoGeometryCudfIdentity::ZERO,
        ),
        (
            "CUDA column without a storage owner",
            CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
            |c| c.storage_owner = ptr::null_mut(),
        ),
        (
            "CUDA column without CUDA access",
            CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
            |c| c.cuda = ptr::null(),
        ),
        (
            "unknown residency",
            CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
            |c| c.residency = 99,
        ),
        (
            "CUDA access struct size",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |c| unsafe { (*c.cuda.cast_mut()).struct_size += 8 },
        ),
        (
            "CUDA access struct size plus one",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |c| unsafe { (*c.cuda.cast_mut()).struct_size += 1 },
        ),
        (
            "CUDA access reserved",
            CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
            |c| unsafe { (*c.cuda.cast_mut()).reserved[2] = 1 },
        ),
        (
            "negative CUDA device",
            CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
            |c| unsafe { (*c.cuda.cast_mut()).device_ordinal = -1 },
        ),
        (
            "zero CUDA context",
            CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
            |c| unsafe { (*c.cuda.cast_mut()).cuda_context = 0 },
        ),
        (
            "zero CUDA context identity",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |c| unsafe { (*c.cuda.cast_mut()).context_identity = CugeoGeometryCudfIdentity::ZERO },
        ),
        (
            "ready producer with a handle",
            CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH,
            |c| unsafe { (*c.cuda.cast_mut()).producer_handle = 1 },
        ),
        (
            "stream producer without a handle",
            CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH,
            |c| unsafe {
                (*c.cuda.cast_mut()).producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM
            },
        ),
        (
            "unknown producer kind",
            CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH,
            |c| unsafe { (*c.cuda.cast_mut()).producer_kind = 99 },
        ),
    ];
    // The CUDA cases edit the access record through the column's pointer to
    // it; the loop gives each case its own record.
    for &(case, expected, edit) in residency_cases {
        let mut access = cuda_access();
        let mut column = cuda_column;
        column.cuda = &mut access;
        on.column(case, expected, &[column], 0, edit);
    }
    on.column(
        "host column with CUDA access",
        CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
        &base,
        0,
        |c| c.cuda = &cuda,
    );
    on.column(
        "duplicate field id",
        CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD,
        &base,
        1,
        |c| c.field_id = 1,
    );

    // Byte totals over a table, each column valid alone.
    let widest_text = {
        let mut column = text_column(2, 8);
        column.text_chars_bytes = u64::MAX - column.text_offsets_bytes;
        column
    };
    on.column(
        "value extent at u64::MAX",
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        &[widest_text],
        0,
        |_| {},
    );
    on.column(
        "value byte total wrapping",
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
        &[widest_text, int64_column(1)],
        0,
        |_| {},
    );
    // Each bitmask needs (u64::MAX - 9 + 2 + 7) / 8 = 2^61 - 1 bytes: eight
    // sum below u64::MAX, nine wrap it.
    let wide_validity = |count: u32| -> Vec<CugeoGeometryCudfColumnDesc> {
        (1..=count)
            .map(|field_id| bitmask_column(field_id, u64::MAX - 9, u64::MAX))
            .collect()
    };
    let eight = wide_validity(8);
    on.table(
        "validity byte total at its ceiling",
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        &table_of(&eight),
        &eight,
    );
    let nine = wide_validity(9);
    on.table(
        "validity byte total wrapping",
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
        &table_of(&nine),
        &nine,
    );

    // Metadata text: "input" and "rows" with 8192 names of
    // CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES pass CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES by 9 bytes.
    let names = CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES / CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES;
    let under = longest_names(names - 1);
    on.table(
        "metadata text under its ceiling",
        CUGEO_GEOMETRY_CUDF_SUCCESS,
        &table_of(&under),
        &under,
    );
    let over = longest_names(names);
    on.table(
        "metadata text over its ceiling",
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
        &table_of(&over),
        &over,
    );

    // Multi-fault descriptors: the fault the shared check order meets first.
    let multi_table: &[Case<CugeoGeometryCudfTableDesc>] = &[
        (
            "reserved before row ceiling",
            CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
            |t| {
                t.reserved[0] = 1;
                t.row_count = CUGEO_GEOMETRY_CUDF_MAX_ROWS + 1;
            },
        ),
        (
            "empty required name with data: length before emptiness",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |t| {
                t.input_id.size = 0;
            },
        ),
        (
            "input id ceiling before its missing data",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            |t| {
                t.input_id = CugeoGeometryCudfBytes {
                    data: ptr::null(),
                    size: u64::from(CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES) + 1,
                };
            },
        ),
        (
            "identity before column array",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |t| {
                t.table_owner = CugeoGeometryCudfIdentity::ZERO;
                t.columns = ptr::null();
            },
        ),
    ];
    for &(case, expected, edit) in multi_table {
        on.table(case, expected, &table(edit), &base);
    }
    let multi_column: &[ColumnCase] = &[
        (
            "nullability before absent type",
            CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
            0,
            |c| {
                c.nullable = 2;
                c.logical_type = 0;
            },
        ),
        (
            "absent type before zero digest",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            0,
            |c| {
                c.logical_type = 0;
                c.type_digest = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
            },
        ),
        (
            "zero digest before type parameters",
            CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
            0,
            |c| {
                c.decimal_precision = 5;
                c.type_digest = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
            },
        ),
        (
            "text layout before stray values",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            1,
            |c| {
                c.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
                c.values = ptr::dangling::<i64>().cast();
            },
        ),
        (
            "stray values before offset width",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            1,
            |c| {
                c.values_bytes = 8;
                c.text_offset_width = 2;
            },
        ),
        (
            "fixed-width values before validity",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            0,
            |c| {
                c.values_bytes = 8;
                c.validity.data = ptr::dangling();
            },
        ),
        (
            "offset width before stray chars on a fixed-width column",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            0,
            |c| {
                c.text_offset_width = 4;
                c.text_chars = ptr::dangling();
            },
        ),
        (
            "validity before identity",
            CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
            0,
            |c| {
                c.validity.data = ptr::dangling();
                c.column_version = CugeoGeometryCudfIdentity::ZERO;
            },
        ),
        (
            "residency before duplicate field id",
            CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
            1,
            |c| {
                c.field_id = 1;
                c.residency = 99;
            },
        ),
    ];
    for &(case, expected, at, edit) in multi_column {
        on.column(case, expected, &base, at, edit);
    }
    let mut over_with_layout = longest_names(names);
    over_with_layout.last_mut().unwrap().layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
    on.table(
        "metadata text ceiling at the field name before its layout",
        CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
        &table_of(&over_with_layout),
        &over_with_layout,
    );

    provider_cases(&mut on, &cuda);
    on.assert_agree();
}

fn provider_cases(on: &mut Outcomes, cuda: &CugeoGeometryCudfCudaAccess) {
    let base_columns = [int64_column(1)];
    let base = table_of(&base_columns);
    let geometry = CugeoGeometryCudfProviderGeometrySidecarDesc {
        field_id: 3,
        logical_type: CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        timestamp_adjusted_to_utc: CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        nullable: 1,
        layout: CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
        field_name: span(GEOMETRY),
        type_digest: digest(3),
        family_mask: CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
        axes: CUGEO_GEOMETRY_CUDF_AXES_XY,
        srid: 4326,

        row_count: ROW_COUNT,
        provider_object: ptr::dangling_mut::<c_void>(),

        provider_object_kind: CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY,
        provider_object_version: 1,
        provider_identity: digest(4),
        qualification_identity: digest(5),
        geometry_version: CugeoGeometryCudfIdentity::new(40, 41),
        geometry_owner: CugeoGeometryCudfIdentity::new(42, 43),
        row_domain_version: base.row_domain_version,
        row_domain_owner: base.row_domain_owner,
        storage_owner: ptr::dangling_mut::<CugeoGeometryCudfExternalOwner>(),
        cuda,
        ..CugeoGeometryCudfProviderGeometrySidecarDesc::new()
    };
    let geometries = [geometry];
    let fixture = ProviderBase {
        table: &base,
        columns: &base_columns,
        cuda,
    };
    let provider_of = |geometries: &[CugeoGeometryCudfProviderGeometrySidecarDesc]| {
        CugeoGeometryCudfProviderSpatialTableDesc {
            table: &base,
            geometry_count: geometries.len() as u64,
            geometries: geometries.as_ptr(),
            ..CugeoGeometryCudfProviderSpatialTableDesc::new()
        }
    };

    let wrapper_cases: &[Case<CugeoGeometryCudfProviderSpatialTableDesc>] = &[
        (
            "valid provider spatial table",
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            |_| {},
        ),
        (
            "provider struct size",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |p| p.struct_size += 8,
        ),
        (
            "provider struct size plus one",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |p| p.struct_size += 1,
        ),
        (
            "provider reserved",
            CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
            |p| p.reserved[0] = 1,
        ),
        (
            "provider without a base table",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |p| p.table = ptr::null(),
        ),
        (
            "geometry count above the record ceiling",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            |p| p.geometry_count = u64::from(CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) + 1,
        ),
        (
            "provider without geometries",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |p| p.geometry_count = 0,
        ),
        (
            "geometry count without an array",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |p| p.geometries = ptr::null(),
        ),
    ];
    for &(case, expected, edit) in wrapper_cases {
        let mut provider = provider_of(&geometries);
        edit(&mut provider);
        on.provider(case, expected, &provider, &fixture, &geometries);
    }
    let mut stale_base = base;
    stale_base.table_owner = CugeoGeometryCudfIdentity::ZERO;
    let mut with_stale_base = provider_of(&geometries);
    with_stale_base.table = &stale_base;
    on.provider(
        "base table fault",
        CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
        &with_stale_base,
        &ProviderBase {
            table: &stale_base,
            ..fixture
        },
        &geometries,
    );

    let geometry_cases: &[Case<CugeoGeometryCudfProviderGeometrySidecarDesc>] = &[
        (
            "geometry struct size",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| g.struct_size += 8,
        ),
        (
            "geometry struct size plus one",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| g.struct_size += 1,
        ),
        (
            "geometry reserved",
            CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
            |g| g.reserved[0] = 1,
        ),
        (
            "geometry name above the name ceiling",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            |g| g.field_name = span(&OVERLONG_NAME),
        ),
        (
            "geometry name size without data",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |g| g.field_name.data = ptr::null(),
        ),
        (
            "geometry name not UTF-8",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| g.field_name = span(NOT_UTF8),
        ),
        (
            "geometry nullability 2",
            CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
            |g| g.nullable = 2,
        ),
        ("Geography sidecar", CUGEO_GEOMETRY_CUDF_SUCCESS, |g| {
            g.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
        }),
        ("Int64 sidecar", CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, |g| {
            g.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64
        }),
        (
            "sidecar in the WKB layout",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            |g| g.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
        ),
        (
            "unknown provider object kind",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            |g| g.provider_object_kind += 1,
        ),
        (
            "provider object version 0",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            |g| g.provider_object_version = 0,
        ),
        (
            "no geometry family",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            |g| g.family_mask = 0,
        ),
        (
            "unknown geometry family",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            |g| g.family_mask |= 1 << 7,
        ),
        ("every geometry family", CUGEO_GEOMETRY_CUDF_SUCCESS, |g| {
            g.family_mask = 0x7f
        }),
        ("axes 0", CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, |g| g.axes = 0),
        ("axes past ANY", CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, |g| {
            g.axes = CUGEO_GEOMETRY_CUDF_AXES_ANY + 1
        }),
        ("XYZM axes", CUGEO_GEOMETRY_CUDF_SUCCESS, |g| {
            g.axes = CUGEO_GEOMETRY_CUDF_AXES_XYZM
        }),
        ("mixed axes", CUGEO_GEOMETRY_CUDF_SUCCESS, |g| {
            g.axes = CUGEO_GEOMETRY_CUDF_AXES_ANY
        }),
        (
            "zero geometry type digest",
            CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
            |g| g.type_digest = CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ),
        (
            "geometry rows other than the table's",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |g| g.row_count = 1,
        ),
        (
            "geometry without a provider object",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| g.provider_object = ptr::null_mut(),
        ),
        (
            "geometry without a storage owner",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| g.storage_owner = ptr::null_mut(),
        ),
        (
            "zero provider identity",
            CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
            |g| g.provider_identity = CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ),
        (
            "zero qualification identity",
            CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
            |g| g.qualification_identity = CugeoGeometryCudfDigest256 { bytes: [0; 32] },
        ),
        (
            "zero geometry version",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |g| g.geometry_version = CugeoGeometryCudfIdentity::ZERO,
        ),
        (
            "zero geometry owner",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |g| g.geometry_owner = CugeoGeometryCudfIdentity::ZERO,
        ),
        (
            "zero geometry row domain version",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |g| g.row_domain_version = CugeoGeometryCudfIdentity::ZERO,
        ),
        (
            "zero geometry row domain owner",
            CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
            |g| g.row_domain_owner = CugeoGeometryCudfIdentity::ZERO,
        ),
        (
            "geometry of another row domain",
            CUGEO_GEOMETRY_CUDF_STALE_DATA,
            |g| g.row_domain_owner = CugeoGeometryCudfIdentity::new(99, 100),
        ),
        (
            "geometry without CUDA access",
            CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
            |g| g.cuda = ptr::null(),
        ),
        (
            "geometry sharing an Int64 column's field id",
            CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD,
            |g| g.field_id = 1,
        ),
        (
            "geometry with rejected rows",
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            rejected,
        ),
        (
            "geometry rejection encoding",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| g.rejection_encoding = u32::MAX,
        ),
        (
            "rejection mask of another length",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |g| {
                rejected(g);
                g.rejected_bytes += 1
            },
        ),
        (
            "rejection bytes without a mask",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |g| {
                rejected(g);
                g.rejected = ptr::null()
            },
        ),
        (
            "rejection mask without a status",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| {
                rejected(g);
                g.rejection_status = CUGEO_GEOMETRY_CUDF_SUCCESS
            },
        ),
        (
            "rejection status without a mask",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| g.rejection_status = CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
        ),
        (
            "rejection mask without a message",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| {
                rejected(g);
                g.rejection_message = CugeoGeometryCudfBytes {
                    data: ptr::null(),
                    size: 0,
                }
            },
        ),
        (
            "rejection message without a mask",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| g.rejection_message = span(REJECTION),
        ),
        (
            "rejection message not UTF-8",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| {
                rejected(g);
                g.rejection_message = span(NOT_UTF8)
            },
        ),
        (
            "rejection message above the name ceiling",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            |g| {
                rejected(g);
                g.rejection_message = span(&OVERLONG_NAME)
            },
        ),
        (
            "rejection message size without data",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |g| {
                rejected(g);
                g.rejection_message.data = ptr::null()
            },
        ),
    ];
    for &(case, expected, edit) in geometry_cases {
        let mut edited = geometries;
        edit(&mut edited[0]);
        on.provider(case, expected, &provider_of(&edited), &fixture, &edited);
    }
    let mut zero_context = cuda_access();
    zero_context.cuda_context = 0;
    let mut edited = geometries;
    edited[0].cuda = &zero_context;
    on.provider(
        "geometry CUDA access without a context",
        CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
        &provider_of(&edited),
        &fixture,
        &edited,
    );
    // The base table's text and the sidecar names share one ceiling: "input",
    // "rows" and 8191 names of CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES fit it; one more
    // name, the sidecar's, passes it by 9 bytes.
    let names = CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES / CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES;
    for (case, expected, base_names) in [
        (
            "base and sidecar metadata text under its ceiling",
            CUGEO_GEOMETRY_CUDF_SUCCESS,
            names - 2,
        ),
        (
            "sidecar name over the base table's metadata text ceiling",
            CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            names - 1,
        ),
    ] {
        let long_columns = longest_names(base_names);
        let long_base = table_of(&long_columns);
        let long_geometries = [CugeoGeometryCudfProviderGeometrySidecarDesc {
            field_id: base_names + 1,
            field_name: span(&LONGEST_NAME),
            ..geometry
        }];
        let long_provider = CugeoGeometryCudfProviderSpatialTableDesc {
            table: &long_base,
            ..provider_of(&long_geometries)
        };
        on.provider(
            case,
            expected,
            &long_provider,
            &ProviderBase {
                table: &long_base,
                columns: &long_columns,
                cuda,
            },
            &long_geometries,
        );
    }

    let twice = [geometry, geometry];
    on.provider(
        "two geometries of one field id",
        CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD,
        &provider_of(&twice),
        &fixture,
        &twice,
    );

    let multi_geometry: &[Case<CugeoGeometryCudfProviderGeometrySidecarDesc>] = &[
        (
            "geometry ABI before ownership",
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
            |g| {
                g.struct_size = 0;
                g.provider_object = ptr::null_mut();
            },
        ),
        (
            "geometry type before type digest",
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            |g| {
                g.layout = 0;
                g.type_digest = CugeoGeometryCudfDigest256 { bytes: [0; 32] };
            },
        ),
        (
            "geometry row count before ownership",
            CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
            |g| {
                g.row_count = 1;
                g.provider_object = ptr::null_mut();
            },
        ),
        (
            "stale row domain before duplicate field id",
            CUGEO_GEOMETRY_CUDF_STALE_DATA,
            |g| {
                g.field_id = 1;
                g.row_domain_version = CugeoGeometryCudfIdentity::new(99, 100);
            },
        ),
    ];
    for &(case, expected, edit) in multi_geometry {
        let mut edited = geometries;
        edit(&mut edited[0]);
        on.provider(case, expected, &provider_of(&edited), &fixture, &edited);
    }
    let mut reserved_and_empty = provider_of(&geometries);
    reserved_and_empty.reserved[0] = 1;
    reserved_and_empty.geometry_count = 0;
    on.provider(
        "provider reserved before geometry count",
        CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
        &reserved_and_empty,
        &fixture,
        &geometries,
    );
}
