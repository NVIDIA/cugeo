// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CSV sources of the native grouped runtime: a declared geometry mapping
//! (`crate::source::CsvSourceOptions`) opened as a `cugeo_geometry_cudf_csv_source`, whose
//! attribute columns are read into a scanner table and whose geometry is
//! built on the device, then imported like a Parquet input.

use super::*;
use crate::{
    data::c_abi::{
        CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB, CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_NONE,
        CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT,
    },
    source::{CsvGeometry, CsvSourceOptions},
};

pub(super) struct NativeCsvSourceHandle {
    image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfCsvSource,
}

impl Drop for NativeCsvSourceHandle {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired source reference.
        unsafe { (self.image.symbols.csv_source_release)(self.raw) };
    }
}

/// An optional descriptor name: empty is `{null, 0}`, as the ABI requires.
fn optional_bytes(value: &[u8]) -> CugeoGeometryCudfBytes {
    if value.is_empty() {
        CugeoGeometryCudfBytes {
            data: ptr::null(),
            size: 0,
        }
    } else {
        bytes(value)
    }
}

fn csv_source_info() -> CugeoGeometryCudfCsvSourceInfo {
    CugeoGeometryCudfCsvSourceInfo {
        row_count: 0,
        column_count: 0,
        geometry_mode: 0,
        srid: 0,
        path: optional_bytes(&[]),
        file_bytes: 0,
        ..CugeoGeometryCudfCsvSourceInfo::new()
    }
}

impl NativeGroupedRequestRuntime {
    /// Return the context's CSV source for `path` under `options`, opening
    /// it on first use (the file is read once per mapping; its text columns
    /// stay resident). The cache key is the path and the whole mapping: one
    /// file mapped as two relations with different geometry columns, modes,
    /// SRIDs or delimiters is two sources.
    pub(super) fn csv_source(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        options: &CsvSourceOptions,
    ) -> Result<Rc<NativeCsvSourceHandle>, NativeGroupedRequestError> {
        if let Some((_, _, source)) = context
            .csv_sources
            .iter()
            .find(|(opened, mapping, _)| opened == path && mapping == options)
        {
            return Ok(Rc::clone(source));
        }
        let text = path.to_str().ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_csv_source_open",
                "local CSV paths must be valid UTF-8",
            )
        })?;
        let empty: &[u8] = &[];
        let (mode, geometry, x, y) = match &options.geometry {
            CsvGeometry::None => (CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_NONE, empty, empty, empty),
            CsvGeometry::PointXy { x, y } => (
                CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY,
                empty,
                x.as_bytes(),
                y.as_bytes(),
            ),
            CsvGeometry::Wkt { column } => (
                CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT,
                column.as_bytes(),
                empty,
                empty,
            ),
            CsvGeometry::HexWkb { column } => (
                CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB,
                column.as_bytes(),
                empty,
                empty,
            ),
        };
        let descriptor = CugeoGeometryCudfCsvSourceDesc {
            path: bytes(text.as_bytes()),
            geometry_mode: mode,
            srid: options.srid,
            geometry_column: optional_bytes(geometry),
            x_column: optional_bytes(x),
            y_column: optional_bytes(y),
            z_column: optional_bytes(empty),
            geometry_name: optional_bytes(empty),
            delimiter: options.delimiter,
            quote: 0,
            ..CugeoGeometryCudfCsvSourceDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context and descriptor remain live for this blocking
        // open and the output pointer is initialized.
        let status = unsafe {
            (self.image.symbols.csv_source_open)(
                context.raw,
                &descriptor,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status("cugeo_geometry_cudf_csv_source_open", status, &diagnostic)?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_csv_source_open"));
        }
        let source = Rc::new(NativeCsvSourceHandle {
            image: Arc::clone(&self.image),
            raw,
        });
        context
            .csv_sources
            .push((path.to_owned(), options.clone(), Rc::clone(&source)));
        Ok(source)
    }

    pub(super) fn discover_csv_columns(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        options: &CsvSourceOptions,
    ) -> Result<
        (
            DiscoveredSource,
            Option<u64>,
            Vec<CugeoGeometryCudfParquetColumnInfo>,
        ),
        NativeGroupedRequestError,
    > {
        let handle = self.csv_source(context, path, options)?;
        let mut info = csv_source_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source handle and initialized output are live.
        let status = unsafe {
            (self.image.symbols.csv_source_get_info)(handle.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_csv_source_get_info",
            status,
            &diagnostic,
        )?;
        if info.column_count > u32::MAX as u64 {
            return Err(NativeGroupedRequestError::contract(
                "discover CSV schema",
                "source has more addressable fields than FieldId",
            ));
        }
        let mut columns = Vec::with_capacity(info.column_count as usize);
        for ordinal in 0..info.column_count {
            let mut column = parquet_column_info();
            // SAFETY: the source handle and initialized output are live.
            let status = unsafe {
                (self.image.symbols.csv_source_get_column_info)(
                    handle.raw,
                    ordinal,
                    &mut column,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_csv_source_get_column_info",
                status,
                &diagnostic,
            )?;
            columns.push(column);
        }
        // The whole file is read at open, so its row count is exact.
        Ok((DiscoveredSource::Csv(handle), Some(info.row_count), columns))
    }

    /// Read the projected attribute columns of a CSV source and build its
    /// declared geometry on the device, then import both like a Parquet
    /// input. SRID 0 uses the Binary/ST_GeomFromWKB surface; nonzero SRIDs
    /// retain source-owned Geometry. Neither has a raw byte form.
    pub(super) fn load_csv_projected(
        &self,
        context: &mut NativeGroupedContext,
        program: &NativeGroupedProgram,
        source: &crate::source::BoundParquetSource,
        options: &CsvSourceOptions,
        projection: &GroupedInputProjection,
    ) -> Result<GroupedLoadedInput<NativeGroupedTable>, NativeGroupedRequestError> {
        const OPERATION: &str = "load projected CSV input";
        if projection.row_filter().is_some() {
            return Err(NativeGroupedRequestError::not_executable(
                OPERATION,
                format!(
                    "relation {} is a CSV source, which has no scan-filter pushdown",
                    projection.relation().as_str()
                ),
            ));
        }
        let handle = self.csv_source(
            context,
            source_path(source, "load projected CSV input")?,
            options,
        )?;
        let geometry_ordinals = projection
            .geometries()
            .iter()
            .map(|geometry| {
                projection
                    .fields()
                    .iter()
                    .position(|field| field.id == geometry.field())
                    .ok_or_else(|| {
                        NativeGroupedRequestError::contract(
                            OPERATION,
                            "geometry field is absent from the exact projection",
                        )
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ordinary = (0..projection.fields().len())
            .filter(|ordinal| !geometry_ordinals.contains(ordinal))
            .collect::<Vec<_>>();
        let column_names = ordinary
            .iter()
            .map(|&ordinal| bytes(projection.fields()[ordinal].name.as_bytes()))
            .collect::<Vec<_>>();
        let descriptor = CugeoGeometryCudfParquetProjection {
            column_count: column_names.len() as u64,
            columns: pointer_or_null(&column_names),
            input_id: bytes(projection.relation().as_str().as_bytes()),
            row_domain_name: bytes(projection.row_domain().as_bytes()),
            ..CugeoGeometryCudfParquetProjection::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source, descriptor and projected names remain live for
        // the complete blocking read.
        let status = unsafe {
            (self.image.symbols.csv_source_read)(handle.raw, &descriptor, &mut raw, &mut diagnostic)
        };
        check_status("cugeo_geometry_cudf_csv_source_read", status, &diagnostic)?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_csv_source_read"));
        }
        let scanner = NativeScannerTable {
            image: Arc::clone(&self.image),
            raw,
        };
        let mut table_info = table_info();
        // SAFETY: the scanner table and initialized output remain live.
        let status = unsafe {
            (self.image.symbols.table_get_info)(scanner.raw, &mut table_info, &mut diagnostic)
        };
        check_status("cugeo_geometry_cudf_table_get_info", status, &diagnostic)?;
        if table_info.column_count != ordinary.len() as u64
            || table_info.table_version.is_zero()
            || table_info.table_owner.is_zero()
            || table_info.row_domain_version.is_zero()
            || table_info.row_domain_owner.is_zero()
        {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_table_get_info",
                "CSV scanner table has a mismatched column count or zero identity",
            ));
        }
        let views =
            self.borrow_scanner_views(context, projection, &scanner, &table_info, &ordinary)?;

        let mut decoded = Vec::with_capacity(geometry_ordinals.len());
        for (geometry_projection, &geometry_ordinal) in
            projection.geometries().iter().zip(&geometry_ordinals)
        {
            let geometry_kind = match geometry_projection.role() {
                crate::grouped_request::GroupedInputRole::Points => CUGEO_GEOMETRY_CUDA_POINT,
                crate::grouped_request::GroupedInputRole::Regions => CUGEO_GEOMETRY_CUDA_REGION,
                crate::grouped_request::GroupedInputRole::Any => CUGEO_GEOMETRY_CUDA_ANY,
            };
            let field = &projection.fields()[geometry_ordinal];
            validate_geometry_source(program, projection, geometry_projection, field)?;
            let srid = geometry_srid(geometry_projection.value_type())?;
            if geometry_projection.policy()
                == cugeo_geometry_plan::functions::WkbDecodePolicy::Unary
                && srid != options.srid
            {
                return Err(NativeGroupedRequestError {
                    operation: "decode projected CSV geometry",
                    status: Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_DATA_CONTRACT),
                    observed_family_refusal: false,
                    refuted: None,
                    capability_gap: false,
                    conflicting_library: None,
                    bare_detail: false,
                    exhausted_device: false,
                    input_row_rejected: false,
                    detail: format!(
                        "relation {} column {} is declared with SRID {} but the query reads it as SRID {srid}",
                        projection.relation().as_str(),
                        field.name,
                        options.srid
                    ),
                });
            }
            let geometry_version = context.identity()?;
            let identity = CugeoGeometryCudaGeometryIdentity {
                hi: geometry_version.hi,
                lo: geometry_version.lo,
                assurance_hi: 0,
                assurance_lo: 0,
                assurance: CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,
                srid,
                srid_mode: cugeo_geometry_cuda::raw::SRID_UNIFORM,
            };
            let mut geometry_raw = ptr::null_mut();
            let mut geometry_info = CugeoGeometryCudaGeometryInfo::default();
            let mut report = CugeoGeometryCudfCsvGeometryReport::new();
            let admit = projection.admits_malformed_rows(geometry_projection);
            let mut rejections = CugeoGeometryCudfDecodeRejections::new();
            diagnostic = new_diagnostic();
            // SAFETY: the source handle, identity and outputs stay live through
            // this blocking decode.
            let status = unsafe {
                (self.image.symbols.csv_source_decode_geometry)(
                    handle.raw,
                    geometry_kind,
                    if geometry_projection.has_explicit_srid() {
                        crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_GEOMETRY_EXPLICIT_SRID
                    } else {
                        0
                    },
                    &identity,
                    if admit {
                        CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED
                    } else {
                        0
                    },
                    if admit {
                        &mut rejections
                    } else {
                        ptr::null_mut()
                    },
                    &mut geometry_raw,
                    &mut geometry_info,
                    &mut report,
                    &mut diagnostic,
                )
            };
            if let Err(error) = check_status(
                "cugeo_geometry_cudf_csv_source_decode_geometry",
                status,
                &diagnostic,
            ) {
                if let Some(refusal) =
                    error.unadmitted_malformed_record(projection, geometry_projection)
                {
                    return Err(refusal);
                }
                if error.status != Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) {
                    return Err(error);
                }
                // A layout kind that excludes a row's family refuses the side
                // the plan chose for this column.
                let row = (report.row_statuses_final == 1 && report.failed_rows != 0)
                    .then_some(report.first_failure_row);
                let mut error = error.map_detail(|detail| {
                    decode_not_executable_detail(
                        detail,
                        projection.relation().as_str(),
                        &field.name,
                        geometry_projection.consumer(),
                        geometry_kind,
                        "unsupported",
                        row,
                    )
                });
                error.observed_family_refusal = geometry_kind != CUGEO_GEOMETRY_CUDA_ANY;
                error.refuted = refuted_family(
                    projection,
                    &field.name,
                    geometry_kind,
                    geometry_projection.declared_family_mask(),
                );
                return Err(error);
            }
            if geometry_raw.is_null() {
                return Err(null_success(
                    "cugeo_geometry_cudf_csv_source_decode_geometry",
                ));
            }
            let geometry = NativeGeometry {
                image: Arc::clone(&self.image),
                raw: geometry_raw,
            };
            // The decode names a row of the file, a row of the table it read.
            let rejections = DecodedRejections::take(
                &self.image,
                "cugeo_geometry_cudf_csv_source_decode_geometry",
                &rejections,
                &Some,
            )?;
            if geometry_info.axes_mask & !CUGEO_GEOMETRY_CUDA_AXES_MASK_XY != 0
                && !geometry_projection.preserves_geography_axes()
            {
                return Err(NativeGroupedRequestError::not_executable(
                    "decode projected CSV geometry",
                    format!(
                        "relation {} column {} has Z or M ordinates; only XY geometry executes",
                        projection.relation().as_str(),
                        field.name
                    ),
                ));
            }
            // Family support depends on the consumer. A declaration failure
            // uses the family check below.
            let declared = geometry_projection.declared_family_mask();
            let observed = geometry_info.family_mask;
            if let Some((family, detail)) =
                decode_only_family_detail(observed, geometry_projection.consumer())
                    .filter(|_| declared == 0 || observed & !declared == 0)
            {
                return Err(NativeGroupedRequestError {
                    operation: "cugeo_geometry_cudf_csv_source_decode_geometry",
                    status: Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE),
                    observed_family_refusal: geometry_kind != CUGEO_GEOMETRY_CUDA_ANY,
                    refuted: None,
                    capability_gap: false,
                    conflicting_library: None,
                    bare_detail: false,
                    exhausted_device: false,
                    input_row_rejected: false,
                    detail: decode_not_executable_detail(
                        &detail,
                        projection.relation().as_str(),
                        &field.name,
                        geometry_projection.consumer(),
                        geometry_kind,
                        family,
                        None,
                    ),
                });
            }
            // NULL rows add no family. A column without present rows
            // reports its layout's default family; a CSV geometry declares
            // no family (POINT_XY declares Point, its only family), so the
            // default never violates a declaration.
            validate_decoded_geometry(
                projection,
                geometry_projection,
                geometry_kind,
                table_info.row_count,
                geometry_version,
                srid,
                geometry_info.family_mask,
                &geometry_info,
            )?;
            decoded.push(DecodedGeometry::new(
                geometry_ordinal,
                geometry,
                geometry_info,
                geometry_version,
                srid,
                rejections,
            ));
        }
        let retained_bytes = table_info.owned_device_bytes;
        self.import_scanned(
            context,
            program,
            projection,
            scanner,
            &table_info,
            &views,
            decoded,
            retained_bytes,
        )
    }
}
