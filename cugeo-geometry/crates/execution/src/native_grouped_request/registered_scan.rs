// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The source a streamed or partitioned input is read from in row
//! ranges (Parquet, FileGDB or a registered table), and the row ranges of a
//! registered table's projection under a scan budget.

use super::parquet_scan::ScanPlan;
use super::registered_source::RegisteredLoadBytes;
use super::*;
use crate::file_query::PartitionRequest;

/// A source an input can be read from in contiguous row ranges.
pub(super) enum RangeSource<'a> {
    Parquet(Rc<NativeParquetSourceHandle>),
    FileGdb(Rc<NativeFileGdbSourceHandle>),
    Kml(Rc<NativeKmlSourceHandle>),
    GeoPackage(Rc<NativeGeoPackageSourceHandle>),
    OsmPbf(Rc<NativeOsmPbfSourceHandle>),
    Registered(&'a RegisteredTable),
}

impl NativeGroupedRequestRuntime {
    /// Retain a file or registered row-range source; None for whole-only readers.
    pub(super) fn range_source<'a>(
        &self,
        context: &mut NativeGroupedContext,
        source: &'a crate::source::BoundParquetSource,
    ) -> Result<Option<RangeSource<'a>>, NativeGroupedRequestError> {
        if let Some(table) = source.registered() {
            return Ok(Some(RangeSource::Registered(table)));
        }
        match (source.format(), source.path()) {
            (Some(crate::source::LocalFileFormat::Parquet), Some(path)) => {
                Ok(Some(RangeSource::Parquet(self.parquet_source(
                    context,
                    path,
                    crate::source::LocalFileFormat::Parquet,
                )?)))
            }
            (Some(crate::source::LocalFileFormat::FileGdb), Some(path)) => {
                let options = source.layer().ok_or_else(|| {
                    NativeGroupedRequestError::contract(
                        "plan FileGDB scan",
                        "an explicit logical layer is required",
                    )
                })?;
                Ok(Some(RangeSource::FileGdb(self.filegdb_source(
                    context,
                    path,
                    &options.layer,
                )?)))
            }
            (Some(crate::source::LocalFileFormat::Kml), Some(path)) => {
                Ok(Some(RangeSource::Kml(self.kml_source(
                    context,
                    path,
                    source.layer().map_or("", |o| o.layer.as_str()),
                )?)))
            }
            (Some(crate::source::LocalFileFormat::GeoPackage), Some(path)) => {
                Ok(Some(RangeSource::GeoPackage(self.geopackage_source(
                    context,
                    path,
                    source.layer().map_or("", |o| o.layer.as_str()),
                )?)))
            }
            (Some(crate::source::LocalFileFormat::OsmPbf), Some(path)) => {
                Ok(Some(RangeSource::OsmPbf(self.osm_pbf_source(
                    context,
                    path,
                    source.layer().map_or("", |o| o.layer.as_str()),
                )?)))
            }
            _ => Ok(None),
        }
    }

    /// The budget of one streamed chunk of `source` beside `resident`: the
    /// streamed-scan share within the Parquet chunk ceiling for a Parquet
    /// file, and for a registered table the share of the device memory limit
    /// or, without one, of the device memory available.
    pub(super) fn streamed_chunk_budget(
        &self,
        context: &NativeGroupedContext,
        source: &RangeSource<'_>,
        resident: &[NativeGroupedTable],
    ) -> Result<StreamedScanBudget, NativeGroupedRequestError> {
        let resources = self.query_resources();
        let share = streamed_scan_budget(&resources, resident, context.info.maximum_rows)?;
        Ok(match source {
            RangeSource::Parquet(_) => within_parquet_chunk_ceiling(share),
            RangeSource::Registered(_)
            | RangeSource::FileGdb(_)
            | RangeSource::GeoPackage(_)
            | RangeSource::Kml(_)
            | RangeSource::OsmPbf(_) => registered_range_budget(
                share,
                resources.device_memory_limit_bytes,
                self.device_memory(context)?.available_bytes,
            ),
        })
    }

    /// Whether a streamed scan of `projection` over `source` beside
    /// `resident` reads ahead: a Parquet file whose chunk size, within the
    /// Parquet chunk ceiling, fits twice in its input share ([`reads_ahead`]),
    /// read without a native geometry field. The native read of such a field
    /// creates the chunk's geometry in the spatial child, which executions
    /// reconcile around their own work.
    pub(super) fn streamed_reads_ahead(
        &self,
        context: &mut NativeGroupedContext,
        source: &crate::source::BoundParquetSource,
        projection: &GroupedInputProjection,
        resident: &[NativeGroupedTable],
    ) -> Result<bool, NativeGroupedRequestError> {
        if projection.fields().iter().any(|field| {
            matches!(
                field.value_type.data,
                DataType::Geometry(_) | DataType::Geography(_)
            )
        }) {
            return Ok(false);
        }
        if !matches!(
            self.range_source(context, source)?,
            Some(RangeSource::Parquet(_))
        ) {
            return Ok(false);
        }
        let share =
            streamed_scan_share(&self.query_resources(), resident, context.info.maximum_rows)?;
        Ok(reads_ahead(share, within_parquet_chunk_ceiling(share)))
    }

    /// The contiguous row ranges of `projection` over `source` within
    /// `budget`, with the estimated device bytes a complete load of it and a
    /// load of every row in ranges allocate. `request` is the plan's intent:
    /// a first plan ([`PartitionRequest::IfNeeded`], also for a streamed
    /// scan) or one after an exhaustion. Ranges of a registered table follow
    /// [`registered_load_ranges`]; a Parquet plan does not depend on it.
    pub(super) fn plan_range_scan(
        &self,
        context: &NativeGroupedContext,
        source: &RangeSource<'_>,
        projection: &GroupedInputProjection,
        budget: StreamedScanBudget,
        request: PartitionRequest,
    ) -> Result<ScanPlan, NativeGroupedRequestError> {
        match source {
            RangeSource::Parquet(parquet) => self.plan_parquet_scan(parquet, projection, budget),
            RangeSource::FileGdb(handle) => {
                let mut info = CugeoGeometryCudfFilegdbSourceInfo::new();
                let mut diagnostic = new_diagnostic();
                // SAFETY: the retained source and initialized output stay live.
                let status = unsafe {
                    (self.image.symbols.filegdb_source_get_info)(
                        handle.raw,
                        &mut info,
                        &mut diagnostic,
                    )
                };
                check_status(
                    "cugeo_geometry_cudf_filegdb_source_get_info",
                    status,
                    &diagnostic,
                )?;
                let load = RegisteredLoadBytes {
                    complete: info.record_bytes,
                    range: info.record_bytes,
                };
                Ok(ScanPlan {
                    ranges: registered_load_ranges(info.row_count, load, budget, request),
                    estimated_bytes: load.complete,
                    range_bytes: load.range,
                })
            }
            RangeSource::Kml(handle) => {
                let mut info = CugeoGeometryCudfKmlSourceInfo::new();
                let mut diagnostic = new_diagnostic();
                // SAFETY: the retained source and initialized output stay live.
                let status = unsafe {
                    (self.image.symbols.kml_source_get_info)(handle.raw, &mut info, &mut diagnostic)
                };
                check_status(
                    "cugeo_geometry_cudf_kml_source_get_info",
                    status,
                    &diagnostic,
                )?;
                let load = RegisteredLoadBytes {
                    complete: info.file_bytes,
                    range: info.file_bytes,
                };
                Ok(ScanPlan {
                    ranges: registered_load_ranges(info.row_count, load, budget, request),
                    estimated_bytes: load.complete,
                    range_bytes: load.range,
                })
            }
            RangeSource::GeoPackage(handle) => {
                let mut info = CugeoGeometryCudfGeopackageSourceInfo::new();
                let mut diagnostic = new_diagnostic();
                // SAFETY: the retained source and initialized output stay live.
                let status = unsafe {
                    (self.image.symbols.geopackage_source_get_info)(
                        handle.raw,
                        &mut info,
                        &mut diagnostic,
                    )
                };
                check_status(
                    "cugeo_geometry_cudf_geopackage_source_get_info",
                    status,
                    &diagnostic,
                )?;
                let load = RegisteredLoadBytes {
                    complete: info.record_bytes,
                    range: info.record_bytes,
                };
                Ok(ScanPlan {
                    ranges: registered_load_ranges(info.row_count, load, budget, request),
                    estimated_bytes: load.complete,
                    range_bytes: load.range,
                })
            }
            RangeSource::OsmPbf(handle) => {
                let mut info = CugeoGeometryCudfOsmPbfSourceInfo::new();
                let mut diagnostic = new_diagnostic();
                // SAFETY: the retained source and initialized output stay live.
                let status = unsafe {
                    (self.image.symbols.osm_pbf_source_get_info)(
                        handle.raw,
                        &mut info,
                        &mut diagnostic,
                    )
                };
                check_status(
                    "cugeo_geometry_cudf_osm_pbf_source_get_info",
                    status,
                    &diagnostic,
                )?;
                let load = RegisteredLoadBytes {
                    complete: info.file_bytes,
                    range: info.file_bytes,
                };
                Ok(ScanPlan {
                    ranges: registered_load_ranges(info.row_count, load, budget, request),
                    estimated_bytes: load.complete,
                    range_bytes: load.range,
                })
            }
            RangeSource::Registered(table) => {
                let load = self.registered_load_bytes(context, table, projection)?;
                let rows = table.row_count();
                let ranges = registered_load_ranges(rows, load, budget, request);
                if query_profile_enabled() {
                    eprintln!(
                        "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"scan_plan\",\"input\":\"{}\",\"registered\":1,\"rows\":{},\"estimated_bytes\":{},\"range_bytes\":{},\"chunks\":{},\"maximum_chunk_rows\":{},\"budget_bytes\":{},\"budget_rows\":{}}}",
                        projection.relation().as_str(),
                        rows,
                        load.complete,
                        load.range,
                        ranges.len(),
                        ranges.iter().map(|range| range.row_count).max().unwrap_or(0),
                        budget.maximum_chunk_bytes,
                        budget.maximum_chunk_rows,
                    );
                }
                Ok(ScanPlan {
                    ranges,
                    estimated_bytes: load.complete,
                    range_bytes: load.range,
                })
            }
        }
    }
}

/// The row ranges of `row_count` registered rows whose loads allocate `load`
/// within `budget`: for a first plan one range when a complete load fits a
/// byte-bounded budget; otherwise, and always after an exhaustion, ranges
/// sized from the range loads and the byte and row budgets.
pub(super) fn registered_load_ranges(
    row_count: u64,
    load: RegisteredLoadBytes,
    budget: StreamedScanBudget,
    request: PartitionRequest,
) -> Vec<CugeoGeometryCudfParquetRowRange> {
    if request == PartitionRequest::IfNeeded
        && budget.maximum_chunk_bytes != 0
        && load.complete <= budget.maximum_chunk_bytes
        && row_count <= budget.maximum_chunk_rows
    {
        return registered_ranges(row_count, 0, budget);
    }
    registered_ranges(row_count, load.range, budget)
}

/// Contiguous ranges covering rows `[0, row_count)` in order, each of at most
/// `budget.maximum_chunk_rows` rows and, sized at the input's mean bytes per
/// row from `estimated_bytes`, at most `budget.maximum_chunk_bytes` (no
/// byte bound when it is 0); a range holds at least one row.
pub(super) fn registered_ranges(
    row_count: u64,
    estimated_bytes: u64,
    budget: StreamedScanBudget,
) -> Vec<CugeoGeometryCudfParquetRowRange> {
    let mut rows_per_range = budget.maximum_chunk_rows.max(1);
    if budget.maximum_chunk_bytes != 0 && row_count != 0 {
        let row_bytes = estimated_bytes.div_ceil(row_count).max(1);
        rows_per_range = rows_per_range.min((budget.maximum_chunk_bytes / row_bytes).max(1));
    }
    let mut ranges = Vec::new();
    let mut first_row = 0_u64;
    while first_row < row_count {
        let rows = rows_per_range.min(row_count - first_row);
        ranges.push(CugeoGeometryCudfParquetRowRange::span(first_row, rows));
        first_row += rows;
    }
    ranges
}

#[cfg(test)]
mod tests {
    use super::super::registered_source::exported_wkb_bound;
    use super::*;

    fn spans(ranges: &[CugeoGeometryCudfParquetRowRange]) -> Vec<(u64, u64)> {
        ranges
            .iter()
            .map(|range| (range.first_row, range.row_count))
            .collect()
    }

    fn budget(maximum_chunk_bytes: u64, maximum_chunk_rows: u64) -> StreamedScanBudget {
        StreamedScanBudget {
            maximum_chunk_bytes,
            maximum_chunk_rows,
        }
    }

    #[test]
    fn ranges_cover_every_row_contiguously_within_the_row_and_byte_bounds() {
        // 10 rows of 100 bytes: 250 bytes admit 2 rows a range.
        assert_eq!(
            spans(&registered_ranges(10, 1_000, budget(250, 1_000))),
            [(0, 2), (2, 2), (4, 2), (6, 2), (8, 2)]
        );
        // The row bound is tighter than the byte bound.
        assert_eq!(
            spans(&registered_ranges(7, 70, budget(1 << 30, 3))),
            [(0, 3), (3, 3), (6, 1)]
        );
        // No byte bound (a row override): rows only.
        assert_eq!(
            spans(&registered_ranges(5, 1 << 40, budget(0, 2))),
            [(0, 2), (2, 2), (4, 1)]
        );
    }

    #[test]
    fn a_fitting_input_is_one_range_and_rows_wider_than_the_budget_take_one_row_each() {
        assert_eq!(
            spans(&registered_ranges(4, 400, budget(1 << 20, 100))),
            [(0, 4)]
        );
        assert_eq!(
            spans(&registered_ranges(3, 3_000, budget(10, 100))),
            [(0, 1), (1, 1), (2, 1)]
        );
        // A partial mean byte rounds up rather than overfilling a range.
        assert_eq!(
            spans(&registered_ranges(3, 4, budget(2, 100))),
            [(0, 1), (1, 1), (2, 1)]
        );
    }

    /// SF10 `trip` with both point columns registered decodes 1.92 GB; under
    /// a 24 GiB limit its share is 6 GiB, which a Parquet chunk's ceiling
    /// would cut to two ranges.
    #[test]
    fn a_registered_input_above_the_parquet_ceiling_within_the_share_is_one_range() {
        const GIB: u64 = 1 << 30;
        let share =
            within_device_memory_limit(scan_budget(None, 24 * GIB, 0, u64::MAX).unwrap(), 24 * GIB);
        let registered = registered_range_budget(share, 24 * GIB, 0);
        assert_eq!(
            spans(&registered_ranges(60_000_000, 1_920_000_000, registered)),
            [(0, 60_000_000)]
        );
        assert_eq!(
            registered_ranges(
                60_000_000,
                1_920_000_000,
                within_parquet_chunk_ceiling(share)
            )
            .len(),
            2
        );
    }

    /// 200M native XY points export 4.2 GB of WKB. A complete load binds
    /// the decoded geometry and keeps that WKB whole within its 8 GiB share.
    #[test]
    fn a_kept_decoded_export_past_int32_stays_whole_when_the_budget_fits() {
        const GIB: u64 = 1 << 30;
        const ROWS: u64 = 200_000_000;
        let info = CugeoGeometryCudaGeometryInfo {
            kind: CUGEO_GEOMETRY_CUDA_POINT,
            rows: ROWS,
            ..CugeoGeometryCudaGeometryInfo::default()
        };
        let exported = exported_wkb_bound(&info);
        assert_eq!(exported, 21 * ROWS);
        assert!(exported > i32::MAX as u64);
        let load = RegisteredLoadBytes {
            range: exported + 16 * ROWS,
            complete: exported,
        };
        let share = registered_range_budget(
            within_device_memory_limit(scan_budget(None, 32 * GIB, 0, u64::MAX).unwrap(), 32 * GIB),
            32 * GIB,
            0,
        );
        assert_eq!(share.maximum_chunk_bytes, 8 * GIB);
        assert_eq!(
            spans(&registered_load_ranges(
                ROWS,
                load,
                share,
                PartitionRequest::IfNeeded
            )),
            [(0, ROWS)]
        );
        let ranges = registered_load_ranges(
            ROWS,
            load,
            budget(2 * GIB, u64::MAX),
            PartitionRequest::IfNeeded,
        );
        assert!(ranges.len() > 1);
        assert_eq!(
            ranges.iter().map(|range| range.row_count).sum::<u64>(),
            ROWS
        );
        for range in ranges {
            assert!(range.row_count * 37 <= 2 * GIB);
        }
    }

    /// A registered input whose complete load binds its stored geometry
    /// allocates nothing for it and is read whole on a first plan, though its
    /// range loads, which export and decode the column, exceed the budget.
    /// After an exhaustion it is read in ranges sized from its range loads.
    #[test]
    fn a_complete_load_that_fits_is_one_range_on_a_first_plan_only() {
        let load = RegisteredLoadBytes {
            range: 630_000_000,
            complete: 0,
        };
        let first = PartitionRequest::IfNeeded;
        assert_eq!(
            spans(&registered_load_ranges(
                10_000_000,
                load,
                budget(268_435_456, u64::MAX),
                first
            )),
            [(0, 10_000_000)]
        );
        // Without a byte bound (a row override) the rows alone decide.
        assert_eq!(
            registered_load_ranges(10_000_000, load, budget(0, 4_000_000), first).len(),
            3
        );
        // After an exhaustion: 63 bytes a row, so a 157,500,000-byte budget
        // (half the range loads, halved once) admits 2,500,000 rows a range.
        let after = PartitionRequest::AfterExhaustion { halvings: 1 };
        assert_eq!(
            registered_load_ranges(10_000_000, load, budget(157_500_000, u64::MAX), after).len(),
            4
        );
    }

    #[test]
    fn an_empty_table_has_no_ranges() {
        assert!(registered_ranges(0, 0, budget(1 << 20, 100)).is_empty());
        assert!(registered_ranges(0, 0, budget(0, 1)).is_empty());
    }
}
