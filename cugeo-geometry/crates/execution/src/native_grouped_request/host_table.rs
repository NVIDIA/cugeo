// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The columnar host copy of a retained result ([`HostResultTable`])
//! and its Arrow C data export.
//!
//! The native schema export decides the Arrow formats and field metadata;
//! the host table copies them.

use super::host_geoarrow::{geoarrow_shape, HostGeoArrow};
use super::*;
use crate::contain_panic;
use crate::data::arrow::{
    one_batch_stream, release_schema, ArrowArray, ArrowArrayStream, ArrowSchema, SchemaCopy,
};
use std::{ffi::CStr, os::raw::c_void};

/// One result column in host memory, in Arrow's physical layout: a validity
/// bitmap (absent for a non-nullable field), and values, offsets and payload
/// exactly as the native host export wrote them.
pub struct HostResultColumn {
    field: Field,
    validity: Option<Box<[u8]>>,
    null_count: usize,
    values: HostResultValues,
}

/// The value buffers of a [`HostResultColumn`]. Date is `Int32` days;
/// Timestamp and Duration are `Int64` ticks in the field's unit; Numeric is
/// `Text`; Geometry is `Binary` in the field's EWKB or ISO WKB encoding, or
/// `GeoArrow` for a native GeoArrow field.
pub enum HostResultValues {
    /// An Arrow bitmap, one bit per row.
    Boolean(Box<[u8]>),
    Int32(Vec<i32>),
    Int64(Vec<i64>),
    Float64(Vec<f64>),
    /// Unscaled values of `scale` fractional digits, as Arrow decimal64.
    Decimal64 {
        values: Vec<i64>,
        scale: u8,
    },
    /// Unscaled values of `scale` fractional digits, as Arrow decimal128.
    Decimal128 {
        values: Vec<i128>,
        scale: u8,
    },
    /// Int64 offsets into UTF-8 bytes; every row is valid UTF-8.
    Text {
        offsets: Vec<i64>,
        bytes: Vec<u8>,
    },
    /// Int64 offsets into bytes.
    Binary {
        offsets: Vec<i64>,
        bytes: Vec<u8>,
    },
    /// Native GeoArrow of one geometry type.
    GeoArrow(HostGeoArrow),
}

/// A retained result copied to host memory column by column, with the Arrow
/// schema of its device export. Independently owned: it stays valid after
/// the result, its session and their native state are released.
pub struct HostResultTable {
    row_count: u64,
    columns: Vec<HostResultColumn>,
    schema: Arc<SchemaCopy>,
}

impl HostResultColumn {
    pub fn field(&self) -> &Field {
        &self.field
    }

    pub fn values(&self) -> &HostResultValues {
        &self.values
    }

    pub fn null_count(&self) -> usize {
        self.null_count
    }

    /// Whether `row` is non-NULL.
    pub fn is_valid(&self, row: usize) -> bool {
        self.validity.as_ref().is_none_or(|bitmap| bit(bitmap, row))
    }
}

impl HostResultValues {
    /// Boolean `row` of an Arrow bitmap.
    pub fn boolean(bitmap: &[u8], row: usize) -> bool {
        bit(bitmap, row)
    }

    /// The bytes of offsets-column `row`.
    pub fn slice<'a>(offsets: &[i64], bytes: &'a [u8], row: usize) -> &'a [u8] {
        // Offsets were checked to start at 0, never decrease and end at
        // `bytes.len()` when the table was built.
        &bytes[offsets[row] as usize..offsets[row + 1] as usize]
    }

    /// Decimal `value` as lossless text with `scale` fractional digits.
    pub fn decimal_text(value: i128, scale: u8) -> String {
        decimal_text(value, scale)
    }
}

fn bit(bitmap: &[u8], row: usize) -> bool {
    bitmap[row / 8] & (1 << (row % 8)) != 0
}

fn pack_bits(bytes: &[u8]) -> Box<[u8]> {
    let mut bitmap = vec![0u8; bytes.len().div_ceil(8)];
    for (row, value) in bytes.iter().enumerate() {
        if *value != 0 {
            bitmap[row / 8] |= 1 << (row % 8);
        }
    }
    bitmap.into_boxed_slice()
}

fn contract(detail: &'static str) -> NativeGroupedRequestError {
    NativeGroupedRequestError::contract("host result table", detail)
}

impl HostResultTable {
    /// Build the table from the native host export's storage and a copy of
    /// the result's device export schema, checking that each column's
    /// storage has the Arrow format the schema names.
    pub(super) fn new(
        row_count: u64,
        fields: &[Field],
        storage: Vec<HostColumnStorage>,
        schema: Arc<SchemaCopy>,
    ) -> Result<Self, NativeGroupedRequestError> {
        let root = schema.schema();
        if usize::try_from(root.n_children).ok() != Some(fields.len())
            || storage.len() != fields.len()
        {
            return Err(contract("schema, fields and host columns differ in count"));
        }
        let mut columns = Vec::with_capacity(fields.len());
        for (slot, (field, storage)) in fields.iter().zip(storage).enumerate() {
            // SAFETY: the schema copy is live with `n_children` children.
            let child = unsafe { &**root.children.add(slot) };
            // SAFETY: as above.
            let format = unsafe { CStr::from_ptr(child.format) }.to_bytes();
            let column = host_column(field.clone(), storage, format)?;
            if let HostResultValues::GeoArrow(geoarrow) = &column.values {
                // SAFETY: as above, with its children.
                let fits = unsafe {
                    geoarrow_schema_fits(child, geoarrow.level_count(), geoarrow.ordinate_count())
                };
                if !fits {
                    return Err(contract(
                        "GeoArrow host column differs from its device export schema",
                    ));
                }
            }
            columns.push(column);
        }
        Ok(Self {
            row_count,
            columns,
            schema,
        })
    }

    pub fn row_count(&self) -> u64 {
        self.row_count
    }

    pub fn columns(&self) -> &[HostResultColumn] {
        &self.columns
    }

    /// The table's Arrow schema: a struct with one child per result field,
    /// with the formats and field metadata of the result's device export.
    pub fn schema(&self) -> &Arc<SchemaCopy> {
        &self.schema
    }

    /// The table as an Arrow C stream of one struct batch. The batch and each
    /// of its children borrow the table's buffers and hold `table` until
    /// released, so a child moved out of the batch stays valid on its own.
    ///
    /// # Errors
    /// Returns a contract error if the retained Arrow schema cannot be copied.
    pub fn arrow_stream(table: &Arc<Self>) -> Result<ArrowArrayStream, NativeGroupedRequestError> {
        let schema = table.schema.copy().map_err(|error| {
            NativeGroupedRequestError::contract("host result table", error.to_string())
        })?;
        Ok(one_batch_stream(schema, table.arrow_array(table)))
    }

    fn arrow_array(&self, owner: &Arc<Self>) -> ArrowArray {
        let length = self.row_count as i64;
        let mut children = Vec::with_capacity(self.columns.len());
        for column in &self.columns {
            let validity = column
                .validity
                .as_ref()
                .map_or(ptr::null(), |bitmap| bitmap.as_ptr().cast::<c_void>());
            let (buffers, nested): (Box<[*const c_void]>, Vec<ArrowArray>) = match &column.values {
                HostResultValues::Boolean(bitmap) => {
                    (Box::new([validity, bitmap.as_ptr().cast()]), Vec::new())
                }
                HostResultValues::Int32(values) => {
                    (Box::new([validity, values.as_ptr().cast()]), Vec::new())
                }
                HostResultValues::Int64(values) => {
                    (Box::new([validity, values.as_ptr().cast()]), Vec::new())
                }
                HostResultValues::Float64(values) => {
                    (Box::new([validity, values.as_ptr().cast()]), Vec::new())
                }
                HostResultValues::Decimal64 { values, .. } => {
                    (Box::new([validity, values.as_ptr().cast()]), Vec::new())
                }
                HostResultValues::Decimal128 { values, .. } => {
                    (Box::new([validity, values.as_ptr().cast()]), Vec::new())
                }
                HostResultValues::Text { offsets, bytes }
                | HostResultValues::Binary { offsets, bytes } => (
                    Box::new([validity, offsets.as_ptr().cast(), bytes.as_ptr().cast()]),
                    Vec::new(),
                ),
                HostResultValues::GeoArrow(geoarrow) => {
                    push_geoarrow(owner, geoarrow, validity, column.null_count, &mut children);
                    continue;
                }
            };
            children.push(host_node(
                owner,
                length,
                column.null_count as i64,
                buffers,
                nested,
            ));
        }
        let mut private = Box::new(HostBatch {
            _table: Arc::clone(owner),
            children,
            child_pointers: Box::new([]),
            root_buffers: Box::new([ptr::null()]),
        });
        private.child_pointers = private
            .children
            .iter_mut()
            .map(ptr::from_mut)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        ArrowArray {
            length,
            null_count: 0,
            offset: 0,
            n_buffers: 1,
            n_children: private.children.len() as i64,
            buffers: private.root_buffers.as_mut_ptr(),
            children: if private.child_pointers.is_empty() {
                ptr::null_mut()
            } else {
                private.child_pointers.as_mut_ptr()
            },
            dictionary: ptr::null_mut(),
            release: Some(release_host_batch),
            private_data: Box::into_raw(private).cast(),
        }
    }
}

/// What a host batch's root holds: the table its buffers belong to and its
/// children, each of which owns its own [`HostChild`].
struct HostBatch {
    _table: Arc<HostResultTable>,
    children: Vec<ArrowArray>,
    child_pointers: Box<[*mut ArrowArray]>,
    root_buffers: Box<[*const c_void]>,
}

/// What one node below a host batch's root holds: the table its buffers
/// belong to, its buffer pointer list and its own children (a native
/// GeoArrow column's nested arrays), each of which owns its own
/// [`HostChild`].
struct HostChild {
    _table: Arc<HostResultTable>,
    buffers: Box<[*const c_void]>,
    children: Vec<ArrowArray>,
    child_pointers: Box<[*mut ArrowArray]>,
}

/// A node of `length` rows over `buffers` with `children`, holding `owner`
/// until its release.
fn host_node(
    owner: &Arc<HostResultTable>,
    length: i64,
    null_count: i64,
    buffers: Box<[*const c_void]>,
    children: Vec<ArrowArray>,
) -> ArrowArray {
    let mut child = Box::new(HostChild {
        _table: Arc::clone(owner),
        buffers,
        children,
        child_pointers: Box::new([]),
    });
    child.child_pointers = child
        .children
        .iter_mut()
        .map(ptr::from_mut)
        .collect::<Vec<_>>()
        .into_boxed_slice();
    ArrowArray {
        length,
        null_count,
        offset: 0,
        n_buffers: child.buffers.len() as i64,
        n_children: child.children.len() as i64,
        buffers: child.buffers.as_mut_ptr(),
        children: if child.child_pointers.is_empty() {
            ptr::null_mut()
        } else {
            child.child_pointers.as_mut_ptr()
        },
        dictionary: ptr::null_mut(),
        release: Some(release_host_child),
        private_data: Box::into_raw(child).cast(),
    }
}

/// Push the Arrow array of a native GeoArrow column onto `children`, in the
/// shape of its device export schema (checked by [`geoarrow_schema_fits`]):
/// a struct of non-nullable binary64 ordinate children, nested in one
/// non-nullable large list per level, the top node carrying the column's
/// validity.
fn push_geoarrow(
    owner: &Arc<HostResultTable>,
    geoarrow: &HostGeoArrow,
    validity: *const c_void,
    null_count: usize,
    children: &mut Vec<ArrowArray>,
) {
    let level_count = geoarrow.level_count();
    let coordinates = geoarrow.coordinates() as i64;
    let ordinates = (0..geoarrow.ordinate_count())
        .map(|ordinate| {
            host_node(
                owner,
                coordinates,
                0,
                Box::new([ptr::null(), geoarrow.ordinate(ordinate).as_ptr().cast()]),
                Vec::new(),
            )
        })
        .collect();
    let top_validity = |level: usize| if level == 0 { validity } else { ptr::null() };
    let top_nulls = |level: usize| if level == 0 { null_count as i64 } else { 0 };
    let mut node = host_node(
        owner,
        coordinates,
        top_nulls(level_count),
        Box::new([top_validity(level_count)]),
        ordinates,
    );
    for level in (0..level_count).rev() {
        let offsets = geoarrow.level(level);
        node = host_node(
            owner,
            offsets.len() as i64 - 1,
            top_nulls(level),
            Box::new([top_validity(level), offsets.as_ptr().cast()]),
            vec![node],
        );
    }
    children.push(node);
}

/// Whether `schema`, a GeoArrow field of the device export, nests exactly
/// the `levels` large lists and the struct of `ordinates` binary64 children
/// that [`push_geoarrow`] builds.
///
/// # Safety
///
/// `schema` and its children are live Arrow C schemas.
pub(super) unsafe fn geoarrow_schema_fits(
    schema: &ArrowSchema,
    levels: usize,
    ordinates: usize,
) -> bool {
    let format = |node: &ArrowSchema| {
        // SAFETY: a live schema's format is a NUL-terminated string.
        unsafe { CStr::from_ptr(node.format) }.to_bytes()
    };
    let child = |node: &ArrowSchema, index: usize| {
        // SAFETY: the caller checked `index < n_children` of a live schema.
        unsafe { &**node.children.add(index) }
    };
    let mut node = schema;
    for _ in 0..levels {
        if format(node) != b"+L" || node.n_children != 1 {
            return false;
        }
        node = child(node, 0);
    }
    format(node) == b"+s"
        && usize::try_from(node.n_children).ok() == Some(ordinates)
        && (0..ordinates).all(|index| format(child(node, index)) == b"g")
}

unsafe extern "C" fn release_host_child(array: *mut ArrowArray) {
    let _ = contain_panic(|| {
        // SAFETY: Arrow releases a live node once, in its parent or moved out
        // of it; its private data came from `Box::into_raw` in `host_node`.
        let private = unsafe {
            (*array).release = None;
            std::mem::replace(&mut (*array).private_data, ptr::null_mut()).cast::<HostChild>()
        };
        if private.is_null() {
            return;
        }
        // SAFETY: as above.
        let mut node = unsafe { Box::from_raw(private) };
        for child in &mut node.children {
            if let Some(release) = child.release {
                // SAFETY: a child not moved out is live.
                unsafe { release(child) };
            }
        }
    });
}

unsafe extern "C" fn release_host_batch(array: *mut ArrowArray) {
    let _ = contain_panic(|| {
        // SAFETY: Arrow releases a live root once; its private data came from
        // `Box::into_raw` in `arrow_array`.
        let private = unsafe {
            (*array).release = None;
            std::mem::replace(&mut (*array).private_data, ptr::null_mut()).cast::<HostBatch>()
        };
        if private.is_null() {
            return;
        }
        // SAFETY: as above.
        let mut batch = unsafe { Box::from_raw(private) };
        for child in &mut batch.children {
            if let Some(release) = child.release {
                // SAFETY: a child not moved out is live.
                unsafe { release(child) };
            }
        }
    });
}

/// A validity bitmap, absent for a non-nullable column, and its NULL count.
type Validity = (Option<Box<[u8]>>, usize);

fn validity_bitmap(
    validity: Option<Vec<u8>>,
    rows: usize,
) -> Result<Validity, NativeGroupedRequestError> {
    match validity {
        None => Ok((None, 0)),
        Some(bytes) if bytes.len() == rows => {
            let nulls = bytes.iter().filter(|value| **value == 0).count();
            Ok((Some(pack_bits(&bytes)), nulls))
        }
        Some(_) => Err(contract("validity length differs from the row count")),
    }
}

fn checked_offsets(
    offsets: &[i64],
    len: usize,
    rows: usize,
) -> Result<(), NativeGroupedRequestError> {
    if offsets.len() != rows + 1 {
        return Err(contract("offsets length differs from the row count"));
    }
    offset_ranges(offsets, len).map(|_| ())
}

/// One column, after checking its storage against the Arrow `format` the
/// device export publishes for it.
pub(super) fn host_column(
    field: Field,
    storage: HostColumnStorage,
    format: &[u8],
) -> Result<HostResultColumn, NativeGroupedRequestError> {
    let fixed = |expected: &[u8]| format == expected;
    let mismatch = || contract("host column storage differs from its Arrow format");
    let (validity, values, rows) = match storage {
        HostColumnStorage::Boolean { values, validity } if fixed(b"b") => {
            if values.iter().any(|value| *value > 1) {
                return Err(contract("native boolean output is neither 0 nor 1"));
            }
            let rows = values.len();
            (
                validity,
                HostResultValues::Boolean(pack_bits(&values)),
                rows,
            )
        }
        HostColumnStorage::Int32 { values, validity } if fixed(b"i") || fixed(b"tdD") => {
            let rows = values.len();
            (validity, HostResultValues::Int32(values), rows)
        }
        HostColumnStorage::Int64 { values, validity }
            if fixed(b"l") || format.starts_with(b"ts") || format.starts_with(b"tD") =>
        {
            let rows = values.len();
            (validity, HostResultValues::Int64(values), rows)
        }
        HostColumnStorage::Float64 { values, validity } if fixed(b"g") => {
            let rows = values.len();
            (validity, HostResultValues::Float64(values), rows)
        }
        HostColumnStorage::Decimal64 {
            values,
            scale,
            validity,
        } if format.starts_with(b"d:") => {
            let rows = values.len();
            let values = if format.ends_with(b",64") {
                HostResultValues::Decimal64 { values, scale }
            } else {
                // The export widens a Decimal 1..18 to decimal128.
                HostResultValues::Decimal128 {
                    values: values.into_iter().map(i128::from).collect(),
                    scale,
                }
            };
            (validity, values, rows)
        }
        HostColumnStorage::Decimal128 {
            values,
            scale,
            validity,
        } if format.starts_with(b"d:") && !format.ends_with(b",64") => {
            let rows = values.len();
            (
                validity,
                HostResultValues::Decimal128 { values, scale },
                rows,
            )
        }
        HostColumnStorage::Text {
            offsets,
            chars,
            validity,
        } if fixed(b"U") => {
            let rows = offsets.len().saturating_sub(1);
            checked_offsets(&offsets, chars.len(), rows)?;
            let text = std::str::from_utf8(&chars)
                .map_err(|_| contract("native text output is not valid UTF-8"))?;
            if offsets
                .iter()
                .any(|offset| !text.is_char_boundary(*offset as usize))
            {
                return Err(contract("native text output is not valid UTF-8"));
            }
            (
                validity,
                HostResultValues::Text {
                    offsets,
                    bytes: chars,
                },
                rows,
            )
        }
        HostColumnStorage::GeoArrow {
            geometry_type,
            rows,
            offsets,
            values,
            validity,
        } if format
            == match geoarrow_shape(geometry_type) {
                Some((1, ..)) => b"+s".as_slice(),
                _ => b"+L".as_slice(),
            } =>
        {
            let geoarrow = HostGeoArrow::from_packed(geometry_type, rows, offsets, values)?;
            (validity, HostResultValues::GeoArrow(geoarrow), rows)
        }
        HostColumnStorage::Binary {
            offsets,
            bytes,
            validity,
            ..
        } if fixed(b"Z") => {
            let rows = offsets.len().saturating_sub(1);
            checked_offsets(&offsets, bytes.len(), rows)?;
            (validity, HostResultValues::Binary { offsets, bytes }, rows)
        }
        _ => return Err(mismatch()),
    };
    let (validity, null_count) = validity_bitmap(validity, rows)?;
    Ok(HostResultColumn {
        field,
        validity,
        null_count,
        values,
    })
}

impl NativeGroupedResult {
    /// An owned copy of this result's native Arrow schema, its Decimals at
    /// `decimal_width`. Allocates host metadata only; the native schema root
    /// is released before returning.
    ///
    /// # Errors
    /// Returns native schema-export errors or a contract error for a released or
    /// malformed Arrow schema returned by the image.
    pub fn export_schema(
        &mut self,
        decimal_width: ArrowDecimalWidth,
    ) -> Result<SchemaCopy, NativeGroupedRequestError> {
        struct Root(ArrowSchema);
        impl Drop for Root {
            fn drop(&mut self) {
                // SAFETY: this root is exclusively owned here; the enclosing
                // result borrow keeps its image loaded through this release.
                unsafe { release_schema(&mut self.0) };
            }
        }
        let mut root = Root(ArrowSchema::default());
        let mut diagnostic = new_diagnostic();
        let options = decimal_width.options();
        // SAFETY: the result, options and writable schema root remain live
        // throughout the call; the image remains loaded through the root's
        // release.
        let status = unsafe {
            (self.image.symbols.result_export_arrow_schema)(
                self.raw,
                &options,
                &mut root.0,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_result_export_arrow_schema",
            status,
            &diagnostic,
        )?;
        if root.0.release.is_none() {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_export_arrow_schema",
                "native Arrow schema export returned a released root",
            ));
        }
        // SAFETY: the native schema root is live until root drops.
        unsafe { SchemaCopy::of(&root.0) }.map_err(|error| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_result_export_arrow_schema",
                error.to_string(),
            )
        })
    }

    /// Copy the result to host memory as a [`HostResultTable`] with
    /// `schema`, the result's device export schema, checked as
    /// [`Self::export_host`] checks its copy. Synchronous; the result stays
    /// valid.
    ///
    /// # Errors
    /// Propagates [`Self::export_host`] errors.
    pub fn export_host_table(
        &mut self,
        expected_fields: &[Field],
        schema: Arc<SchemaCopy>,
        ordinals: Option<&[usize]>,
    ) -> Result<HostResultTable, NativeGroupedRequestError> {
        let (rows, storage) = self.export_host_storage(expected_fields, ordinals)?;
        if let Some(ordinals) = ordinals {
            let fields = ordinals
                .iter()
                .map(|&ordinal| expected_fields[ordinal].clone())
                .collect::<Vec<_>>();
            let schema = Arc::new(schema.select(ordinals).map_err(|error| {
                NativeGroupedRequestError::contract(
                    "host export schema selection",
                    error.to_string(),
                )
            })?);
            HostResultTable::new(rows, &fields, storage, schema)
        } else {
            HostResultTable::new(rows, expected_fields, storage, schema)
        }
    }
}
