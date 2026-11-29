// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native execution of a planned GeoParquet write (see
//! [`crate::geoparquet_write`]): one projected read of the source relation,
//! one device WKB decode of the geometry column, and one
//! `cugeo_geometry_cudf_geoparquet_write` of the attributes plus the decoded geometry.

use super::{
    borrowed_bytes, bytes, check_status, new_diagnostic, null_success, parquet_column_info,
    parquet_source_info, pointer_or_null, table_cuda_column_view, table_info,
    CugeoGeometryCudaCudaWkbColumnDesc, CugeoGeometryCudaGeometryIdentity,
    CugeoGeometryCudaGeometryInfo, NativeGeometry, NativeGroupedContext, NativeGroupedRequestError,
    NativeGroupedRequestRuntime, NativeParquetSourceHandle, NativeScannerTable,
    CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,
    CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64, CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID,
    CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP,
};
use crate::{
    data::c_abi::{
        CugeoGeometryCudfGeoParquetGeometryColumn, CugeoGeometryCudfGeoParquetWriteDesc,
        CugeoGeometryCudfGeoParquetWriteInfo, CugeoGeometryCudfParquetColumnInfo,
        CugeoGeometryCudfParquetProjection, CUGEO_GEOMETRY_CUDF_AXES_XY,
        CUGEO_GEOMETRY_CUDF_AXES_XYM, CUGEO_GEOMETRY_CUDF_AXES_XYZ, CUGEO_GEOMETRY_CUDF_AXES_XYZM,
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT,
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OMITTED, CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR,
        CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_SPHERICAL,
        CUGEO_GEOMETRY_CUDF_GEOPARQUET_COLUMN_OMIT_CRS,
        CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_REPLACE, CUGEO_GEOMETRY_CUDF_SOURCE_BINARY,
        CUGEO_GEOMETRY_CUDF_TYPE_BINARY, CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE,
        CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID, CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0,
        CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS,
    },
    geoparquet_write::{
        GeoParquetAxes, GeoParquetCrs, GeoParquetEdges, GeoParquetSourceColumn,
        GeoParquetSourceCrs, GeoParquetWritePlan, GeoParquetWritePlanError, GeoParquetWriteRequest,
        GeoParquetWriteSummary,
    },
};
use std::{ffi::c_void, fmt, ptr, sync::Arc};

/// A failed GeoParquet write
/// ([`NativeGroupedRequestRuntime::write_geoparquet`]).
#[derive(Debug)]
pub enum GeoParquetWriteError {
    /// The request does not plan against the source schema: a check Rust
    /// makes before any native call of the write.
    Plan(GeoParquetWritePlanError),
    /// A native call of the write failed, with its status, or a check Rust
    /// makes of its output failed, without one.
    Native(NativeGroupedRequestError),
}

impl fmt::Display for GeoParquetWriteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Plan(error) => error.fmt(formatter),
            Self::Native(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for GeoParquetWriteError {}

/// A byte span whose empty value is the null span the native ABI requires.
fn optional_bytes(value: &str) -> crate::data::c_abi::CugeoGeometryCudfBytes {
    if value.is_empty() {
        crate::data::c_abi::CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        }
    } else {
        bytes(value.as_bytes())
    }
}

fn text(
    value: crate::data::c_abi::CugeoGeometryCudfBytes,
) -> Result<Option<String>, NativeGroupedRequestError> {
    let value = borrowed_bytes(value)?;
    if value.is_empty() {
        return Ok(None);
    }
    String::from_utf8(value).map(Some).map_err(|_| {
        NativeGroupedRequestError::contract(
            "cugeo_geometry_cudf_parquet_source_get_column_info",
            "non-UTF-8 text",
        )
    })
}

/// Bits of `cugeo_geometry_cudf_table_scan_wkb_dimensions` the write refuses: CugeoGeometryCuda
/// XYM (2) and XYZM (3) rows, which GeoParquet 1.1 cannot express, and
/// unrecognized headers (4). XY (0) and XYZ (1) rows are written.
const WKB_DIMENSIONS_REFUSED: u32 = (1 << 2) | (1 << 3) | (1 << 4);

fn source_axes(column: &CugeoGeometryCudfParquetColumnInfo) -> Option<GeoParquetAxes> {
    match column.geometry_axes {
        CUGEO_GEOMETRY_CUDF_AXES_XY => Some(GeoParquetAxes::Xy),
        CUGEO_GEOMETRY_CUDF_AXES_XYZ => Some(GeoParquetAxes::Xyz),
        CUGEO_GEOMETRY_CUDF_AXES_XYM => Some(GeoParquetAxes::Xym),
        CUGEO_GEOMETRY_CUDF_AXES_XYZM => Some(GeoParquetAxes::Xyzm),
        _ => None,
    }
}

fn source_edges(column: &CugeoGeometryCudfParquetColumnInfo) -> GeoParquetEdges {
    match column.geometry_edges {
        CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR => GeoParquetEdges::Planar,
        CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_SPHERICAL => GeoParquetEdges::Spherical,
        _ => GeoParquetEdges::Other,
    }
}

fn source_crs(
    column: &CugeoGeometryCudfParquetColumnInfo,
) -> Result<GeoParquetSourceCrs, NativeGroupedRequestError> {
    Ok(match column.geometry_crs_state {
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OMITTED => GeoParquetSourceCrs::Omitted,
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL => GeoParquetSourceCrs::Null,
        CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT => {
            GeoParquetSourceCrs::Object(text(column.geometry_crs)?.ok_or_else(|| {
                NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_parquet_source_get_column_info",
                    "a crs object without text",
                )
            })?)
        }
        _ => GeoParquetSourceCrs::Other,
    })
}

impl NativeGroupedRequestRuntime {
    /// The single guard against silent M loss: the device WKB decode keeps
    /// Z and M (no XY projection is requested), but GeoParquet 1.1 names Z
    /// only, so a geometry column whose root WKB headers carry M, or are
    /// unrecognized, is refused before decoding.
    fn reject_measured_ordinates(
        &self,
        table: &NativeScannerTable,
        ordinal: u64,
        name: &str,
    ) -> Result<(), NativeGroupedRequestError> {
        let mut mask = 0_u32;
        let mut diagnostic = new_diagnostic();
        // SAFETY: the table and the output are live for this blocking scan.
        let status = unsafe {
            (self.image.symbols.table_scan_wkb_dimensions)(
                table.raw,
                ordinal,
                &mut mask,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_table_scan_wkb_dimensions",
            status,
            &diagnostic,
        )?;
        if mask & WKB_DIMENSIONS_REFUSED != 0 {
            return Err(NativeGroupedRequestError::contract(
                "decode GeoParquet write geometry",
                format!(
                    "geometry column {name:?} has WKB rows with M ordinates or an \
                     unrecognized header (dimension mask {mask:#x}); GeoParquet 1.1 \
                     cannot express M, so the write is refused"
                ),
            ));
        }
        Ok(())
    }

    /// Plan `request` against the source schema and write the GeoParquet
    /// file in `context`. Returns the resolved plan and the native write
    /// summary. The geometry is decoded family-agnostically with Z retained
    /// (a column mixing Point with other families, holding a family the WKB
    /// decoder does not admit, or holding M rows, fails before any output is
    /// created). A request the plan refuses is
    /// [`GeoParquetWriteError::Plan`], before any native call of the write.
    ///
    /// # Errors
    /// Returns `GeoParquetWriteError::Plan` for refused output semantics, or
    /// `Native` for source inspection, decoding, resource, device or file-write errors.
    pub fn write_geoparquet(
        &self,
        context: &mut NativeGroupedContext,
        request: &GeoParquetWriteRequest,
    ) -> Result<(GeoParquetWritePlan, GeoParquetWriteSummary), GeoParquetWriteError> {
        let source = self
            .parquet_source(
                context,
                &request.source,
                crate::source::LocalFileFormat::of_path(&request.source),
            )
            .map_err(GeoParquetWriteError::Native)?;
        let columns = self
            .geoparquet_source_columns(&source)
            .map_err(GeoParquetWriteError::Native)?;
        let plan =
            GeoParquetWritePlan::plan(request, &columns).map_err(GeoParquetWriteError::Plan)?;
        let summary = self
            .write_planned(context, &source, &plan)
            .map_err(GeoParquetWriteError::Native)?;
        Ok((plan, summary))
    }

    /// Read, decode and write the GeoParquet file `plan` describes.
    fn write_planned(
        &self,
        context: &mut NativeGroupedContext,
        source: &NativeParquetSourceHandle,
        plan: &GeoParquetWritePlan,
    ) -> Result<GeoParquetWriteSummary, NativeGroupedRequestError> {
        let names = plan
            .projection()
            .map(|name| bytes(name.as_bytes()))
            .collect::<Vec<_>>();
        let projection = CugeoGeometryCudfParquetProjection {
            column_count: names.len() as u64,
            columns: pointer_or_null(&names),
            input_id: bytes(b"geoparquet-write"),
            row_domain_name: bytes(b"geoparquet-write-rows"),
            ..CugeoGeometryCudfParquetProjection::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: source, descriptor and every projected name remain live for
        // the complete synchronous read.
        let status = unsafe {
            (self.image.symbols.parquet_source_read)(
                source.raw,
                &projection,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_parquet_source_read",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_parquet_source_read"));
        }
        let table = NativeScannerTable {
            image: Arc::clone(&self.image),
            raw,
        };
        let mut info = table_info();
        // SAFETY: the table and initialized output are live.
        let status =
            unsafe { (self.image.symbols.table_get_info)(table.raw, &mut info, &mut diagnostic) };
        check_status("cugeo_geometry_cudf_table_get_info", status, &diagnostic)?;

        let ordinal = plan.attributes.len() as u64;
        let mut view = table_cuda_column_view();
        view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
        // SAFETY: the table and initialized output are live.
        let status = unsafe {
            (self.image.symbols.table_borrow_column_cuda)(
                table.raw,
                ordinal,
                &mut view,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_table_borrow_column_cuda",
            status,
            &diagnostic,
        )?;
        let offsets_flags = match view.offset_width {
            4 => 0,
            8 => CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64,
            _ => {
                return Err(NativeGroupedRequestError::contract(
                    "decode GeoParquet write geometry",
                    "WKB offsets are neither Int32 nor Int64",
                ))
            }
        };
        let validity_encoding = match view.validity.encoding {
            CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID => CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID,
            CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0 => {
                CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP
            }
            _ => {
                return Err(NativeGroupedRequestError::contract(
                    "decode GeoParquet write geometry",
                    "non-Arrow validity encoding",
                ))
            }
        };
        if view.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_BINARY
            || view.row_count != info.row_count
            || borrowed_bytes(view.name)? != plan.geometry.as_bytes()
        {
            return Err(NativeGroupedRequestError::contract(
                "decode GeoParquet write geometry",
                "the projected geometry column is not the planned binary WKB column",
            ));
        }
        self.reject_measured_ordinates(&table, ordinal, &plan.geometry)?;
        let version = context.identity()?;
        let wkb = CugeoGeometryCudaCudaWkbColumnDesc {
            kind: CUGEO_GEOMETRY_CUDA_ANY,
            flags: offsets_flags,
            rows: info.row_count,
            payload_bytes: view.chars_bytes,
            payload: view.chars,
            offsets: view.offsets,
            offsets_bytes: view.offsets_bytes,
            validity: view.validity.data.cast(),
            validity_bytes: view.validity.byte_length,
            validity_bit_offset: view.validity.bit_offset,
            validity_encoding,
            identity: CugeoGeometryCudaGeometryIdentity {
                hi: version.hi,
                lo: version.lo,
                assurance_hi: 0,
                assurance_lo: 0,
                assurance: CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,
                srid: plan.srid,
                srid_mode: cugeo_geometry_cuda::raw::SRID_UNIFORM,
            },
            cuda_context: view.cuda.cuda_context as *mut c_void,
            producer_stream: view.cuda.producer_handle as *mut c_void,
            device_ordinal: view.cuda.device_ordinal,
            row_status: ptr::null_mut(),
            row_status_bytes: 0,
            row_srid: ptr::null_mut(),
            row_srid_bytes: 0,
            report: ptr::null_mut(),
            ..CugeoGeometryCudaCudaWkbColumnDesc::new()
        };
        let mut geometry_raw = ptr::null_mut();
        let mut geometry_info = CugeoGeometryCudaGeometryInfo::default();
        // SAFETY: the borrowed scanner buffers stay immutable and live
        // (`table` is held) through this blocking decode; outputs are initialized.
        let status = unsafe {
            (self.image.symbols.context_decode_wkb_device)(
                context.raw,
                &wkb,
                0,
                ptr::null_mut(),
                &mut geometry_raw,
                &mut geometry_info,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_context_decode_wkb_device",
            status,
            &diagnostic,
        )?;
        if geometry_raw.is_null() {
            return Err(null_success(
                "cugeo_geometry_cudf_context_decode_wkb_device",
            ));
        }
        let geometry = NativeGeometry {
            image: Arc::clone(&self.image),
            raw: geometry_raw,
        };

        let output = plan.output.to_str().ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_geoparquet_write",
                "GeoParquet output paths must be valid UTF-8",
            )
        })?;
        let attribute_columns = (0..ordinal).collect::<Vec<u64>>();
        let (crs_flags, crs) = match &plan.crs {
            GeoParquetCrs::Omitted => (CUGEO_GEOMETRY_CUDF_GEOPARQUET_COLUMN_OMIT_CRS, ""),
            GeoParquetCrs::Null => (0, "null"),
            GeoParquetCrs::Object(object) => (0, object.as_str()),
        };
        let column = CugeoGeometryCudfGeoParquetGeometryColumn {
            flags: crs_flags,
            name: bytes(plan.geometry.as_bytes()),
            covering_name: optional_bytes(plan.covering.as_deref().unwrap_or("")),
            crs: optional_bytes(crs),
            geometry: geometry.raw.cast(),
            ..CugeoGeometryCudfGeoParquetGeometryColumn::new()
        };
        let descriptor = CugeoGeometryCudfGeoParquetWriteDesc {
            flags: if plan.replace {
                CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_REPLACE
            } else {
                0
            },
            path: bytes(output.as_bytes()),
            attributes: table.raw,
            attribute_columns: pointer_or_null(&attribute_columns),
            attribute_column_count: attribute_columns.len() as u64,
            geometry_columns: &column,
            geometry_column_count: 1,
            primary_column: 0,
            chunk_rows: plan.chunk_rows,
            chunk_bytes: plan.chunk_bytes,
            ..CugeoGeometryCudfGeoParquetWriteDesc::new()
        };
        let mut written = CugeoGeometryCudfGeoParquetWriteInfo::new();
        // SAFETY: context, table, geometry, descriptor and every byte span
        // remain live through this blocking write.
        let status = unsafe {
            (self.image.symbols.geoparquet_write)(
                context.raw,
                &descriptor,
                &mut written,
                &mut diagnostic,
            )
        };
        check_status("cugeo_geometry_cudf_geoparquet_write", status, &diagnostic)?;
        if written.rows != info.row_count {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_geoparquet_write",
                "written row count differs from the source rows",
            ));
        }
        drop(geometry);
        drop(table);
        Ok(GeoParquetWriteSummary {
            rows: written.rows,
            chunks: written.chunks,
            wkb_bytes: written.wkb_bytes,
        })
    }

    fn geoparquet_source_columns(
        &self,
        source: &NativeParquetSourceHandle,
    ) -> Result<Vec<GeoParquetSourceColumn>, NativeGroupedRequestError> {
        let mut info = parquet_source_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source handle and initialized output are live.
        let status = unsafe {
            (self.image.symbols.parquet_source_get_info)(source.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_parquet_source_get_info",
            status,
            &diagnostic,
        )?;
        let mut columns = Vec::new();
        for ordinal in 0..info.column_count {
            let mut column = parquet_column_info();
            // SAFETY: the source handle and initialized output are live.
            let status = unsafe {
                (self.image.symbols.parquet_source_get_column_info)(
                    source.raw,
                    ordinal,
                    &mut column,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_parquet_source_get_column_info",
                status,
                &diagnostic,
            )?;
            let name = text(column.name)?.unwrap_or_default();
            let geometry = column.is_geometry == 1;
            columns.push(GeoParquetSourceColumn {
                name,
                binary: column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY,
                writable: column.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE,
                geometry_encoding: if geometry {
                    Some(text(column.geometry_encoding)?.unwrap_or_else(|| "WKB".to_owned()))
                } else {
                    None
                },
                geometry_axes: if geometry { source_axes(&column) } else { None },
                edges: geometry.then(|| source_edges(&column)),
                crs: if geometry {
                    Some(source_crs(&column)?)
                } else {
                    None
                },
                srid: column.geometry_srid,
            });
        }
        Ok(columns)
    }
}
