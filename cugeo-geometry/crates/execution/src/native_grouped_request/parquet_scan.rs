// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::grouped_request::ProjectionRowFilter;

/// A row filter's `cugeo_geometry_cudf_parquet_row_filter` operands.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct RowFilterOperands<'a> {
    pub kind: u32,
    pub text: &'a [u8],
    pub integer_literal: i64,
    pub integer_literal_unsigned: u32,
}

/// The kind and literal operands of `filter` (all zero or empty without
/// one). An integer literal is a signed 64-bit value and goes with the
/// unsigned flag clear, so the native read compares it by value.
pub(crate) fn row_filter_operands(filter: Option<&ProjectionRowFilter>) -> RowFilterOperands<'_> {
    let (kind, text, integer_literal) = match filter.map(|filter| filter.literal()) {
        None => (CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_NONE, &[][..], 0),
        Some(RowFilterLiteral::Text(text)) => (
            CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL,
            text.as_bytes(),
            0,
        ),
        Some(RowFilterLiteral::Integer(value)) => (
            CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL,
            &[][..],
            *value,
        ),
    };
    RowFilterOperands {
        kind,
        text,
        integer_literal,
        integer_literal_unsigned: 0,
    }
}

impl NativeGroupedRequestRuntime {
    /// Return the context's source for `path`, opening it on first use.
    /// Other local file formats are cataloged but not yet routed to native
    /// execution: they fail closed here.
    pub(super) fn parquet_source(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        format: crate::source::LocalFileFormat,
    ) -> Result<Rc<NativeParquetSourceHandle>, NativeGroupedRequestError> {
        if format != crate::source::LocalFileFormat::Parquet {
            return Err(unrouted_source(path, format));
        }
        if let Some((_, source)) = context
            .parquet_sources
            .iter()
            .find(|(opened, _)| opened == path)
        {
            return Ok(Rc::clone(source));
        }
        let identity = warm::parquet_identity(path);
        if let Some(source) = identity
            .as_ref()
            .and_then(|files| context.warm.footer(path, files))
        {
            context
                .parquet_sources
                .push((path.to_owned(), Rc::clone(&source)));
            return Ok(source);
        }
        let source = Rc::new(self.open_parquet_source(context, path)?);
        if let Some(files) = identity {
            if warm::parquet_identity(path).as_ref() == Some(&files) {
                context.warm.retain_footer(path, files, Rc::clone(&source));
            }
        }
        context
            .parquet_sources
            .push((path.to_owned(), Rc::clone(&source)));
        Ok(source)
    }

    fn open_parquet_source(
        &self,
        context: &NativeGroupedContext,
        path: &Path,
    ) -> Result<NativeParquetSourceHandle, NativeGroupedRequestError> {
        let path = path.to_str().ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_parquet_source_open",
                "local Parquet paths must be valid UTF-8",
            )
        })?;
        let descriptor = CugeoGeometryCudfParquetSourceDesc {
            path: bytes(path.as_bytes()),
            ..CugeoGeometryCudfParquetSourceDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context and descriptor remain live for this synchronous
        // metadata open and the output pointer is initialized.
        let status = unsafe {
            (self.image.symbols.parquet_source_open)(
                context.raw,
                &descriptor,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_parquet_source_open",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_parquet_source_open"));
        }
        Ok(NativeParquetSourceHandle {
            image: Arc::clone(&self.image),
            raw,
        })
    }

    /// Read `projection`'s columns, except the one at projection ordinal
    /// `omitted`, whole or in `range`, filtered and pruned as it plans.
    pub(super) fn read_projected_source(
        &self,
        source: &NativeParquetSourceHandle,
        projection: &GroupedInputProjection,
        range: Option<CugeoGeometryCudfParquetRowRange>,
        omitted: Option<usize>,
    ) -> Result<ProjectedSourceRead, NativeGroupedRequestError> {
        require_ordinary_columns(projection)?;
        let column_names = projection
            .fields()
            .iter()
            .enumerate()
            .filter(|(ordinal, _)| omitted != Some(*ordinal))
            .map(|(_, field)| bytes(field.name.as_bytes()))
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
        if let Some(range) = range {
            if projection.row_filter().is_some() {
                return Err(NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_parquet_source_read_rows",
                    "a filtered scan is never streamed in row ranges",
                ));
            }
            let mut info = CugeoGeometryCudfParquetRangeReadInfo {
                source_row_count: 0,
                first_row: 0,
                row_count: 0,
                row_groups_total: 0,
                row_groups_read: 0,
                files_read: 0,
                ..CugeoGeometryCudfParquetRangeReadInfo::new()
            };
            // SAFETY: source, descriptor, range and every projected name remain
            // live for the complete synchronous range read.
            let status = unsafe {
                (self.image.symbols.parquet_source_read_rows)(
                    source.raw,
                    &descriptor,
                    &range,
                    &mut raw,
                    &mut info,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_parquet_source_read_rows",
                status,
                &diagnostic,
            )?;
            if raw.is_null() {
                return Err(null_success("cugeo_geometry_cudf_parquet_source_read_rows"));
            }
            let table = NativeScannerTable {
                image: Arc::clone(&self.image),
                raw,
            };
            if info.first_row != range.first_row
                || info.row_count != range.row_count
                || info.row_groups_read > info.row_groups_total
                || range
                    .first_row
                    .checked_add(range.row_count)
                    .is_none_or(|end| end > info.source_row_count)
            {
                return Err(NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_parquet_source_read_rows",
                    "range read evidence differs from the requested source rows",
                ));
            }
            return Ok(ProjectedSourceRead {
                table,
                filtered: None,
                files_read: Some(info.files_read),
            });
        }
        let projected_name = |field: FieldId, what: &str| {
            projection
                .fields()
                .iter()
                .find(|projected| projected.id == field)
                .map(|projected| projected.name.as_bytes())
                .ok_or_else(|| {
                    NativeGroupedRequestError::contract(
                        "cugeo_geometry_cudf_parquet_source_read_filtered",
                        format!("scan {what} field is absent from the exact projection"),
                    )
                })
        };
        let filter = projection.row_filter();
        // A planned prune applies only to a column whose source metadata
        // gives row-group bounds; any other source reads unpruned.
        let prune = match projection.bbox_prune() {
            Some(prune) => {
                let name = projected_name(prune.field(), "prune")?;
                self.parquet_column_bbox_prunable(source, name)?
                    .then_some((prune, name))
            }
            None => None,
        };
        if filter.is_none() && prune.is_none() {
            // SAFETY: source, descriptor and every projected name remain live
            // for the complete synchronous projected read.
            let status = unsafe {
                (self.image.symbols.parquet_source_read)(
                    source.raw,
                    &descriptor,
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
            return Ok(ProjectedSourceRead {
                table: NativeScannerTable {
                    image: Arc::clone(&self.image),
                    raw,
                },
                filtered: None,
                files_read: None,
            });
        }
        let column = filter
            .map(|filter| projected_name(filter.field(), "filter"))
            .transpose()?;
        let prune_column = prune.map(|(_, name)| name);
        let [prune_xmin, prune_ymin, prune_xmax, prune_ymax] =
            prune.map_or([0.0; 4], |(prune, _)| prune.envelope());
        let RowFilterOperands {
            kind,
            text,
            integer_literal,
            integer_literal_unsigned,
        } = row_filter_operands(filter);
        let row_filter = CugeoGeometryCudfParquetRowFilter {
            kind,
            prune: if prune.is_some() {
                CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX
            } else {
                CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_NONE
            },
            column: bytes(column.unwrap_or_default()),
            literal: bytes(text),
            integer_literal,
            integer_literal_unsigned,
            prune_column: bytes(prune_column.unwrap_or_default()),
            prune_xmin,
            prune_ymin,
            prune_xmax,
            prune_ymax,
            ..CugeoGeometryCudfParquetRowFilter::new()
        };
        let mut info = CugeoGeometryCudfParquetFilteredReadInfo {
            source_row_count: 0,
            selected_rows: 0,
            row_groups_total: 0,
            row_groups_read: 0,
            row_groups_pruned: 0,
            files_read: 0,
            ..CugeoGeometryCudfParquetFilteredReadInfo::new()
        };
        // SAFETY: source, descriptor, filter and every borrowed name/literal
        // remain live for the complete synchronous filtered read.
        let status = unsafe {
            (self.image.symbols.parquet_source_read_filtered)(
                source.raw,
                &descriptor,
                &row_filter,
                &mut raw,
                &mut info,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_parquet_source_read_filtered",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success(
                "cugeo_geometry_cudf_parquet_source_read_filtered",
            ));
        }
        let table = NativeScannerTable {
            image: Arc::clone(&self.image),
            raw,
        };
        if filter.is_none() && info.row_groups_pruned == 0 {
            // A prune alone that excluded nothing is a complete read with no
            // row domain (see cugeo_geometry_cudf_parquet_source_read_filtered).
            if info.selected_rows != info.source_row_count
                || info.row_groups_read != info.row_groups_total
            {
                return Err(NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_parquet_source_read_filtered",
                    "an unpruned prune-only read must be a complete read",
                ));
            }
            return Ok(ProjectedSourceRead {
                table,
                filtered: None,
                files_read: Some(info.files_read),
            });
        }
        let mut rows = vec![0_u64; usize::try_from(info.selected_rows).unwrap_or(usize::MAX)];
        let mut count = 0_u64;
        diagnostic = new_diagnostic();
        // SAFETY: the scanner table is live and `rows` has exactly `len` slots.
        let status = unsafe {
            (self.image.symbols.table_copy_source_rows_host)(
                table.raw,
                rows.as_mut_ptr(),
                rows.len() as u64,
                &mut count,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_table_copy_source_rows_host",
            status,
            &diagnostic,
        )?;
        if count != info.selected_rows
            || info.selected_rows > info.source_row_count
            || info.row_groups_read > info.row_groups_total
            || info.row_groups_pruned > info.row_groups_total - info.row_groups_read
            || (prune.is_none()
                && kind != CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL
                && info.row_groups_pruned != 0)
            || rows.windows(2).any(|pair| pair[0] >= pair[1])
            || rows
                .last()
                .is_some_and(|last| *last >= info.source_row_count)
        {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_parquet_source_read_filtered",
                "filtered row domain lacks strictly increasing in-range source row identities",
            ));
        }
        Ok(ProjectedSourceRead {
            table,
            filtered: Some(FilteredRowDomain {
                source_rows: rows,
                source_row_count: info.source_row_count,
                row_groups_read: info.row_groups_read,
                row_groups_total: info.row_groups_total,
                row_groups_pruned: info.row_groups_pruned,
            }),
            files_read: Some(info.files_read),
        })
    }

    /// Whether `name` is a source column cugeo_geometry_cudf can prune row groups by.
    fn parquet_column_bbox_prunable(
        &self,
        source: &NativeParquetSourceHandle,
        name: &[u8],
    ) -> Result<bool, NativeGroupedRequestError> {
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
            if borrowed_bytes(column.name)? == name {
                return Ok(column.is_geometry == 1 && column.bbox_prunable == 1);
            }
        }
        Ok(false)
    }

    pub(super) fn plan_parquet_scan(
        &self,
        source: &NativeParquetSourceHandle,
        projection: &GroupedInputProjection,
        budget: StreamedScanBudget,
    ) -> Result<ScanPlan, NativeGroupedRequestError> {
        require_ordinary_columns(projection)?;
        let plan_start = std::time::Instant::now();
        let column_names = projection
            .fields()
            .iter()
            .map(|field| bytes(field.name.as_bytes()))
            .collect::<Vec<_>>();
        let descriptor = CugeoGeometryCudfParquetProjection {
            column_count: column_names.len() as u64,
            columns: pointer_or_null(&column_names),
            input_id: bytes(projection.relation().as_str().as_bytes()),
            row_domain_name: bytes(projection.row_domain().as_bytes()),
            ..CugeoGeometryCudfParquetProjection::new()
        };
        let request = CugeoGeometryCudfParquetScanRequest {
            maximum_chunk_bytes: budget.maximum_chunk_bytes,
            maximum_chunk_rows: budget.maximum_chunk_rows,
            additional_row_bytes: DECODED_POINT_BYTES
                .saturating_mul(projection.geometries().len() as u64),
            ..CugeoGeometryCudfParquetScanRequest::new()
        };
        let mut info = CugeoGeometryCudfParquetScanPlanInfo {
            source_row_count: 0,
            row_groups_total: 0,
            estimated_bytes: 0,
            chunk_count: 0,
            maximum_chunk_rows: 0,
            maximum_chunk_estimated_bytes: 0,
            ..CugeoGeometryCudfParquetScanPlanInfo::new()
        };
        let mut diagnostic = new_diagnostic();
        // SAFETY: a zero-capacity sizing call writes only the info record.
        let status = unsafe {
            (self.image.symbols.parquet_source_plan_scan)(
                source.raw,
                &descriptor,
                &request,
                ptr::null_mut(),
                0,
                &mut info,
                &mut diagnostic,
            )
        };
        if status != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED || info.chunk_count == 0 {
            check_status(
                "cugeo_geometry_cudf_parquet_source_plan_scan",
                status,
                &diagnostic,
            )?;
            return Ok(ScanPlan {
                ranges: Vec::new(),
                estimated_bytes: info.estimated_bytes,
                range_bytes: info.estimated_bytes,
            });
        }
        let capacity = usize::try_from(info.chunk_count).map_err(|_| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_parquet_source_plan_scan",
                "planned chunk count exceeds host addressing",
            )
        })?;
        let mut ranges = vec![CugeoGeometryCudfParquetRowRange::default(); capacity];
        diagnostic = new_diagnostic();
        // SAFETY: `ranges` has exactly `capacity` initialized slots.
        let status = unsafe {
            (self.image.symbols.parquet_source_plan_scan)(
                source.raw,
                &descriptor,
                &request,
                ranges.as_mut_ptr(),
                ranges.len() as u64,
                &mut info,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_parquet_source_plan_scan",
            status,
            &diagnostic,
        )?;
        if info.chunk_count != ranges.len() as u64 {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_parquet_source_plan_scan",
                "planned chunk count changed between sizing and planning",
            ));
        }
        if query_profile_enabled() {
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"scan_plan\",\"input\":\"{}\",\"rows\":{},\"row_groups\":{},\"estimated_bytes\":{},\"chunks\":{},\"maximum_chunk_rows\":{},\"maximum_chunk_estimated_bytes\":{},\"budget_bytes\":{},\"budget_rows\":{},\"elapsed_ms\":{:.3}}}",
                projection.relation().as_str(),
                info.source_row_count,
                info.row_groups_total,
                info.estimated_bytes,
                info.chunk_count,
                info.maximum_chunk_rows,
                info.maximum_chunk_estimated_bytes,
                budget.maximum_chunk_bytes,
                budget.maximum_chunk_rows,
                query_profile_stage_ms(plan_start),
            );
        }
        Ok(ScanPlan {
            ranges,
            estimated_bytes: info.estimated_bytes,
            range_bytes: info.estimated_bytes,
        })
    }
}

/// A planned scan: its row ranges, and the estimated device bytes a complete
/// load of the projected input allocates and a load of every row in ranges
/// allocates (for a Parquet file both the column bytes plus the decoded point
/// bytes charged per row; for a registered table `registered_load_bytes`).
pub(super) struct ScanPlan {
    pub(super) ranges: Vec<CugeoGeometryCudfParquetRowRange>,
    pub(super) estimated_bytes: u64,
    pub(super) range_bytes: u64,
}
