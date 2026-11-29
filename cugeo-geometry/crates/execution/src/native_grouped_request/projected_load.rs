// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Loading a projected Parquet input (resident or streamed), the scanner
//! owner, and borrowing and importing any scanner table's columns.

use super::*;
use crate::data::c_abi::{
    CUGEO_GEOMETRY_CUDF_AXES_ANY, CUGEO_GEOMETRY_CUDF_AXES_XYM, CUGEO_GEOMETRY_CUDF_AXES_XYZ,
    CUGEO_GEOMETRY_CUDF_AXES_XYZM, CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS,
    CUGEO_GEOMETRY_CUDF_REJECTION_UNIFORM, CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY,
};

impl NativeGroupedRequestRuntime {
    /// Read, decode and import one projected input. With
    /// `release_decoded_wkb` the scanner's WKB columns no Read reads raw are
    /// freed right after decode: resident inputs of a streamed or retried
    /// attempt and every chunk, where residency bounds chunk size, and the
    /// shared tables of a plan with a partner-stream fallback, which its
    /// retry may keep. Other executions keep them until teardown, because
    /// freeing a large allocation with the synchronous CUDA resource delays
    /// the next GPU-heavy phase (+9 to +34 ms at SF1; +24 ms at SF10 for a
    /// 1.5 GB release on the RTX 6000 Ada) for no benefit when the whole input
    /// fits.
    pub(super) fn load_parquet_projected(
        &self,
        context: &mut NativeGroupedContext,
        program: &NativeGroupedProgram,
        source: &crate::source::BoundParquetSource,
        projection: &GroupedInputProjection,
        range: Option<CugeoGeometryCudfParquetRowRange>,
        release_decoded_wkb: bool,
    ) -> Result<GroupedLoadedInput<NativeGroupedTable>, NativeGroupedRequestError> {
        if let Some(map) = source.registered().and_then(|table| table.1.as_ref()) {
            if range.is_some() {
                return Err(NativeGroupedRequestError::contract(
                    "load geometry occurrences",
                    "only whole paired inputs are supported",
                ));
            }
            let original = source.without_geometry_occurrences();
            let loaded = self.load_unmapped_projected(
                context,
                program,
                &original,
                projection,
                None,
                release_decoded_wkb,
                true,
            )?;
            let mut table = loaded.into_table();
            table.geometry_occurrences =
                Some(Box::new(self.own_geometry_occurrences(map.clone())?));
            return Ok(GroupedLoadedInput::new(
                table,
                projection.relation().clone(),
                projection.reads().to_vec(),
                projection.row_domain(),
                map.row_count,
                projection.fields().to_vec(),
            ));
        }
        self.load_unmapped_projected(
            context,
            program,
            source,
            projection,
            range,
            release_decoded_wkb,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_unmapped_projected(
        &self,
        context: &mut NativeGroupedContext,
        program: &NativeGroupedProgram,
        source: &crate::source::BoundParquetSource,
        projection: &GroupedInputProjection,
        range: Option<CugeoGeometryCudfParquetRowRange>,
        release_decoded_wkb: bool,
        preserve_empty_source_identity: bool,
    ) -> Result<GroupedLoadedInput<NativeGroupedTable>, NativeGroupedRequestError> {
        #[cfg(test)]
        let discovered = super::tests::streamed_family_replan::discover_families()
            .then(|| projection.clone().discovering_families());
        #[cfg(test)]
        let projection = discovered.as_ref().unwrap_or(projection);
        if source.input() != projection.relation() {
            return Err(NativeGroupedRequestError::contract(
                "load projected Parquet input",
                "bound source identity differs from the compiled projection",
            ));
        }
        if matches!(
            source.format(),
            Some(
                crate::source::LocalFileFormat::Shapefile
                    | crate::source::LocalFileFormat::GeoJson
                    | crate::source::LocalFileFormat::GeoJsonSeq
            )
        ) {
            if range.is_some() {
                return Err(NativeGroupedRequestError::contract(
                    "load projected vector input",
                    "this vector source is never streamed in row ranges",
                ));
            }
            return self.load_vector_file_projected(context, program, source, projection);
        }
        if matches!(
            source.format(),
            Some(
                crate::source::LocalFileFormat::FlatGeobuf
                    | crate::source::LocalFileFormat::FileGdb
                    | crate::source::LocalFileFormat::GeoPackage
                    | crate::source::LocalFileFormat::Kml
                    | crate::source::LocalFileFormat::OsmPbf
            )
        ) {
            if range.is_some()
                && source.format() == Some(crate::source::LocalFileFormat::FlatGeobuf)
            {
                return Err(NativeGroupedRequestError::contract(
                    "load projected FlatGeobuf input",
                    "a FlatGeobuf source is never streamed in row ranges",
                ));
            }
            return self.load_staged_vector_projected(context, program, source, projection, range);
        }
        if source.format() == Some(crate::source::LocalFileFormat::Csv) {
            let options = source.csv().ok_or_else(|| {
                NativeGroupedRequestError::contract(
                    "load projected CSV input",
                    "a CSV source carries no declared mapping",
                )
            })?;
            if range.is_some() {
                return Err(NativeGroupedRequestError::contract(
                    "load projected CSV input",
                    "a CSV source is never streamed in row ranges",
                ));
            }
            return self.load_csv_projected(context, program, source, options, projection);
        }
        let read = self.read_parquet_projected(
            context,
            source,
            projection,
            range,
            release_decoded_wkb,
            preserve_empty_source_identity,
        )?;
        self.import_parquet_projected(context, program, source, projection, range, read)
    }

    /// The read of a projected Parquet load: the file's row range (or a
    /// registered table's selection) as its scanner table, its device work
    /// complete on the calling thread's stream of the context. Touches no
    /// geometry of the context's spatial child; [`Self::import_parquet_projected`]
    /// decodes and imports it.
    pub(super) fn read_parquet_projected(
        &self,
        context: &mut NativeGroupedContext,
        source: &crate::source::BoundParquetSource,
        projection: &GroupedInputProjection,
        range: Option<CugeoGeometryCudfParquetRowRange>,
        release_decoded_wkb: bool,
        preserve_empty_source_identity: bool,
    ) -> Result<ParquetProjectedRead, NativeGroupedRequestError> {
        let parquet_start = std::time::Instant::now();
        // A registered table's storage is shared by every query that selects
        // it, and a range of it borrows that storage, so its WKB is never
        // released after decode.
        let parquet_source = match source.registered() {
            Some(_) => None,
            None => Some(self.parquet_source(
                context,
                source_path(source, "load projected Parquet input")?,
                source.format().ok_or_else(|| {
                    NativeGroupedRequestError::contract(
                        "load projected Parquet input",
                        "a file source has no format",
                    )
                })?,
            )?),
        };
        let release_decoded_wkb = release_decoded_wkb && source.registered().is_none();
        let geometry_kinds = projection
            .geometries()
            .iter()
            .map(|geometry| geometry_decode_kind(geometry.role()))
            .collect::<Vec<_>>();
        let geometry_srids = projection
            .geometries()
            .iter()
            .map(|geometry| {
                let decode = decode_srid(geometry.value_type())?;
                let assured = projection
                    .fields()
                    .iter()
                    .find(|field| field.id == geometry.field())
                    .and_then(|field| source.wkb_srid(&field.name));
                Ok(match (decode, assured) {
                    (DecodeSrid::Records, Some(srid)) => DecodeSrid::Declared(srid),
                    _ => decode,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // A load is complete when it holds every row of its source: no row
        // range, and for a file no rows its filter or bbox prune drops (a
        // registered selection applies neither).
        let complete = range.is_none()
            && (source.registered().is_some()
                || (projection.row_filter().is_none() && projection.bbox_prune().is_none()));
        let no_rows = range.is_some_and(|range| range.row_count == 0)
            || source
                .registered()
                .is_some_and(|table| table.row_count() == 0);
        let prepared = if no_rows {
            Vec::new()
        } else {
            context.prepared_loads(
                source,
                projection,
                parquet_source.as_deref(),
                complete,
                &geometry_kinds,
                &geometry_srids,
            )
        };
        // A bound geometry whose WKB no Read reads raw is not read at all: a
        // file does not read the column, and a registered selection does not
        // export the WKB of a column the table keeps decoded.
        let omitted = if source.registered().is_some() {
            prepared
                .iter()
                .filter_map(|load| match load {
                    PreparedLoad::Hit { geometry, .. }
                        if !projection.geometries()[*geometry].keeps_wkb() =>
                    {
                        Some(projected_ordinal(projection, *geometry))
                    }
                    _ => None,
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            match prepared.as_slice() {
                [PreparedLoad::Hit { geometry, .. }]
                    if !projection.geometries()[*geometry].keeps_wkb() =>
                {
                    vec![projected_ordinal(projection, *geometry)?]
                }
                _ => vec![],
            }
        };
        let read = match (source.registered(), &parquet_source) {
            (Some(table), _) => ProjectedSourceRead {
                table: self.select_registered(
                    context,
                    table,
                    projection,
                    &omitted,
                    range.unwrap_or(CugeoGeometryCudfParquetRowRange::span(0, table.row_count())),
                    preserve_empty_source_identity,
                )?,
                filtered: None,
                files_read: None,
            },
            (None, Some(parquet_source)) => self.read_projected_source(
                parquet_source,
                projection,
                range,
                omitted.first().copied(),
            )?,
            (None, None) => {
                return Err(NativeGroupedRequestError::contract(
                    "load projected Parquet input",
                    "a file source has no Parquet source",
                ))
            }
        };
        Ok(ParquetProjectedRead {
            parquet_source,
            release_decoded_wkb,
            geometry_kinds,
            geometry_srids,
            prepared,
            omitted,
            read,
            read_ms: query_profile_stage_ms(parquet_start),
        })
    }

    /// Decodes the geometry of a [`Self::read_parquet_projected`] read and
    /// imports it as the projected input of `range`.
    pub(super) fn import_parquet_projected(
        &self,
        context: &mut NativeGroupedContext,
        program: &NativeGroupedProgram,
        source: &crate::source::BoundParquetSource,
        projection: &GroupedInputProjection,
        range: Option<CugeoGeometryCudfParquetRowRange>,
        read: ParquetProjectedRead,
    ) -> Result<GroupedLoadedInput<NativeGroupedTable>, NativeGroupedRequestError> {
        let profile = query_profile_enabled();
        let ParquetProjectedRead {
            parquet_source,
            release_decoded_wkb,
            geometry_kinds,
            geometry_srids,
            prepared,
            omitted,
            read:
                ProjectedSourceRead {
                    table: scanner,
                    filtered,
                    files_read,
                },
            read_ms,
        } = read;
        let info_start = std::time::Instant::now();
        let mut table_info = table_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the scanner table and initialized output remain live.
        let status = unsafe {
            (self.image.symbols.table_get_info)(scanner.raw, &mut table_info, &mut diagnostic)
        };
        check_status("cugeo_geometry_cudf_table_get_info", status, &diagnostic)?;
        if filtered
            .as_ref()
            .is_some_and(|domain| domain.source_rows.len() as u64 != table_info.row_count)
        {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_table_get_info",
                "filtered row domain identity count differs from the scanner table rows",
            ));
        }
        if profile {
            let range_fields = range.map_or_else(String::new, |range| {
                format!(",\"range_first_row\":{}", range.first_row)
            });
            let filtered_fields = filtered.as_ref().map_or(range_fields, |domain| {
                format!(
                    ",\"filtered\":1,\"source_rows\":{},\"row_groups_read\":{},\"row_groups_total\":{},\"row_groups_pruned\":{},\"first_source_row\":{}",
                    domain.source_row_count,
                    domain.row_groups_read,
                    domain.row_groups_total,
                    domain.row_groups_pruned,
                    domain
                        .source_rows
                        .first()
                        .map_or_else(|| "null".to_owned(), u64::to_string),
                )
            });
            let files_fields =
                files_read.map_or_else(String::new, |files| format!(",\"files_read\":{files}"));
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"parquet_read\",\"input\":\"{}\",\"rows\":{},\"columns\":{}{}{},\"elapsed_ms\":{:.3}}}",
                projection.relation().as_str(),
                table_info.row_count,
                projection.fields().len(),
                filtered_fields,
                files_fields,
                read_ms + query_profile_stage_ms(info_start),
            );
        }
        let scanned_columns = projection.fields().len() - omitted.len();
        if table_info.column_count != scanned_columns as u64
            || table_info.table_version.is_zero()
            || table_info.table_owner.is_zero()
            || table_info.row_domain_version.is_zero()
            || table_info.row_domain_owner.is_zero()
        {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_table_get_info",
                "projected scanner table has a mismatched column count or zero identity",
            ));
        }

        let mut originals = BTreeMap::new();
        let mut views = Vec::with_capacity(projection.fields().len());
        let mut scanned = 0_usize;
        for (projected, field) in projection.fields().iter().enumerate() {
            if omitted.contains(&projected) {
                views.push(table_cuda_column_view());
                continue;
            }
            let ordinal = scanned;
            scanned += 1;
            let scanner_field_id = u32::try_from(ordinal)
                .ok()
                .and_then(|value| value.checked_add(1))
                .ok_or_else(|| {
                    NativeGroupedRequestError::contract(
                        "cugeo_geometry_cudf_table_get_column_info",
                        "projected scanner field ID exceeds u32",
                    )
                })?;
            let mut info = table_column_info();
            let status = unsafe {
                (self.image.symbols.table_get_column_info)(
                    scanner.raw,
                    ordinal as u64,
                    &mut info,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_table_get_column_info",
                status,
                &diagnostic,
            )?;
            if info.ordinal != ordinal as u64
                || info.field_id != scanner_field_id
                || borrowed_bytes(info.name)? != field.name.as_bytes()
                || info.nullable != u32::from(field.value_type.nullable)
            {
                return Err(NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_table_get_column_info",
                    format!("scanner schema differs at projected field {}", field.name),
                ));
            }
            if projection.geometries().iter().any(|geometry| {
                geometry.field() == field.id
                    && geometry.encoding()
                        == crate::planning::GeometrySourceEncoding::NativeGeometry
            }) {
                if source.format() == Some(crate::source::LocalFileFormat::Parquet) {
                    let mut facts = parquet_column_info();
                    // SAFETY: the scanner and initialized output remain live.
                    let status = unsafe {
                        (self.image.symbols.table_get_source_column_info)(
                            scanner.raw,
                            ordinal as u64,
                            &mut facts,
                            &mut diagnostic,
                        )
                    };
                    check_status(
                        "cugeo_geometry_cudf_table_get_source_column_info",
                        status,
                        &diagnostic,
                    )?;
                    // All-NULL WKB has no ordinate headers; the native physical
                    // layout still determines its source axes.
                    if facts.geometry_axes != 0
                        && facts.geometry_axes != CUGEO_GEOMETRY_CUDF_AXES_XY
                    {
                        return Err(NativeGroupedRequestError::not_executable(
                                "load native GeoParquet geometry",
                                format!("relation {} column {} has Z or M ordinates; only XY geometry executes",
                                    projection.relation().as_str(), field.name),
                            ));
                    }
                }

                let mut kept = CugeoGeometryCudfSourceGeometryInfo::new();
                let mut raw = ptr::null_mut();
                let mut geometry_info = CugeoGeometryCudaGeometryInfo::default();
                let mut report = CugeoGeometryCudaCudaWkbDecodeReport::default();
                // SAFETY: the scanner and initialized outputs remain live. A successful
                // nonnull result transfers one SDK reference to NativeGeometry.
                let status = unsafe {
                    (self.image.symbols.table_get_source_geometry)(
                        scanner.raw,
                        ordinal as u64,
                        &mut kept,
                        &mut raw,
                        &mut geometry_info,
                        &mut report,
                        &mut diagnostic,
                    )
                };
                check_status(
                    "cugeo_geometry_cudf_table_get_source_geometry",
                    status,
                    &diagnostic,
                )?;
                if !raw.is_null() {
                    originals.insert(
                        projected,
                        (
                            Arc::new(NativeGeometry {
                                image: Arc::clone(&self.image),
                                raw,
                            }),
                            geometry_info,
                            (kept.has_decode_report == 1).then_some(report),
                            kept.present_family_mask,
                            kept.srid,
                        ),
                    );
                    let mut view = table_cuda_column_view();
                    view.ordinal = ordinal as u64;
                    views.push(view);
                    continue;
                }
            }
            let mut view = table_cuda_column_view();
            view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
            let status = unsafe {
                (self.image.symbols.table_borrow_column_cuda)(
                    scanner.raw,
                    ordinal as u64,
                    &mut view,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_table_borrow_column_cuda",
                status,
                &diagnostic,
            )?;
            if view.ordinal != ordinal as u64
                || view.view_flags != CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS
                || view.row_count != table_info.row_count
                || view.source_type != info.source_type
                || view.logical_type != info.logical_type
                || view.nullable != info.nullable
                || view.decimal_precision != info.decimal_precision
                || view.decimal_scale != info.decimal_scale
                || view.time_unit != info.time_unit
                || view.timestamp_adjusted_to_utc != info.timestamp_adjusted_to_utc
                || view.type_digest != info.type_digest
                || borrowed_bytes(view.name)? != field.name.as_bytes()
                || view.cuda.cuda_context != context.info.cuda_context
                || view.cuda.device_ordinal != context.info.device_ordinal
                || view.cuda.context_identity != context.info.context_identity
                || view.cuda.producer_kind != CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM
                || view.cuda.producer_handle == 0
                || view.cuda.producer_identity.is_zero()
            {
                return Err(NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_table_borrow_column_cuda",
                    format!(
                        "scanner CUDA view differs at projected field {}",
                        field.name
                    ),
                ));
            }
            views.push(view);
        }

        let mut decoded = Vec::with_capacity(projection.geometries().len());
        for (index, geometry_projection) in projection.geometries().iter().enumerate() {
            let geometry_kind = geometry_kinds[index];
            let geometry_ordinal = projection
                .fields()
                .iter()
                .position(|field| field.id == geometry_projection.field())
                .ok_or_else(|| {
                    NativeGroupedRequestError::contract(
                        "load projected Parquet input",
                        "geometry field is absent from the exact projection",
                    )
                })?;
            let geometry_source_field = &projection.fields()[geometry_ordinal];
            let geometry_view = &views[geometry_ordinal];
            let native = geometry_projection.encoding()
                == crate::planning::GeometrySourceEncoding::NativeGeometry;
            validate_geometry_source(
                program,
                projection,
                geometry_projection,
                geometry_source_field,
            )?;
            let hit = prepared.iter().find_map(|load| match load {
                PreparedLoad::Hit { geometry, material } if *geometry == index => Some(material),
                _ => None,
            });
            if let Some(material) = hit {
                let version = CugeoGeometryCudfIdentity::new(
                    material.info.identity.hi,
                    material.info.identity.lo,
                );
                check_decoded(
                    projection,
                    geometry_projection,
                    geometry_kind,
                    table_info.row_count,
                    version,
                    material.info.identity.srid,
                    material.report.as_ref(),
                    material.present_families,
                    &material.info,
                    &Some,
                )?;
                if profile {
                    eprintln!(
                        "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"prepared_geometry\",\"input\":\"{}\",\"field\":\"{}\",\"rows\":{},\"geometry_hit\":1}}",
                        projection.relation().as_str(),
                        geometry_source_field.name,
                        table_info.row_count,
                    );
                }
                decoded.push(DecodedGeometry {
                    ordinal: geometry_ordinal,
                    geometry: Arc::clone(&material.geometry),
                    info: material.info,
                    version,
                    srid: material.info.identity.srid,
                    prepared_owner: Some(material.owner),
                    rejections: None,
                });
                continue;
            }
            let materialize = prepared.iter().find_map(|load| match load {
                PreparedLoad::Materialize { geometry, id } if *geometry == index => Some(*id),
                _ => None,
            });
            if let Some((geometry, info, report, present_families, srid)) =
                originals.remove(&geometry_ordinal)
            {
                if info.axes_mask != CUGEO_GEOMETRY_CUDA_AXES_MASK_XY {
                    return Err(NativeGroupedRequestError::not_executable(
                        "load native GeoParquet geometry",
                        format!(
                            "relation {} column {} has Z or M ordinates; only XY geometry executes",
                            projection.relation().as_str(),
                            geometry_source_field.name
                        ),
                    ));
                }
                let version = CugeoGeometryCudfIdentity::new(info.identity.hi, info.identity.lo);
                if matches!(geometry_srids[index], DecodeSrid::Declared(declared) if declared != srid)
                {
                    return Err(NativeGroupedRequestError::contract(
                        "cugeo_geometry_cudf_table_get_source_geometry",
                        "retained source SRID differs from its declaration",
                    ));
                }
                check_decoded(
                    projection,
                    geometry_projection,
                    geometry_kind,
                    table_info.row_count,
                    version,
                    srid,
                    report.as_ref(),
                    present_families,
                    &info,
                    &Some,
                )?;
                let prepared_owner = match materialize {
                    Some(id) => context.materialize_prepared(
                        id,
                        parquet_source.as_deref(),
                        &geometry,
                        &info,
                        report.as_ref(),
                        present_families,
                        geometry_kind,
                        DecodeSrid::Declared(srid),
                        geometry_projection.policy(),
                        geometry_projection.preserves_geography_axes(),
                    )?,
                    None => None,
                };
                decoded.push(DecodedGeometry {
                    ordinal: geometry_ordinal,
                    geometry,
                    info,
                    version,
                    srid,
                    prepared_owner,
                    rejections: None,
                });
                continue;
            }
            // libcudf publishes Int64 offsets for large binary columns; the
            // decoder reads them directly under CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64.
            // Planar consumers may project validated ordinates to XY;
            // explicit geography construction retains the stored dimensions
            // and reads one uniform SRID, so only a planar decode labels
            // values.
            let srid_mode = if geometry_projection.preserves_geography_axes() {
                cugeo_geometry_cuda::raw::SRID_UNIFORM
            } else {
                geometry_srid_mode(geometry_projection.value_type())
            };
            let per_value = srid_mode == cugeo_geometry_cuda::raw::SRID_PER_VALUE;
            let wkb_flags = (if geometry_projection.preserves_geography_axes() {
                0
            } else {
                CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY
            }) | if per_value {
                cugeo_geometry_cuda::raw::WKB_POSTGIS_SRID
            } else {
                0
            } | if geometry_projection.has_explicit_srid() {
                CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID
            } else {
                match geometry_srids[index] {
                    DecodeSrid::Declared(_) => 0,
                    DecodeSrid::Records if !native || !per_value => {
                        CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID
                    }
                    DecodeSrid::Records => 0,
                }
            } | match geometry_view.offset_width {
                4 => 0,
                8 => CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64,
                _ => {
                    return Err(NativeGroupedRequestError::contract(
                        "decode projected WKB",
                        "scanner WKB offsets are neither Int32 nor Int64",
                    ))
                }
            };
            if (!native
                && geometry_projection.encoding() != crate::planning::GeometrySourceEncoding::Wkb)
                || !matches!(
                    geometry_view.logical_type,
                    CUGEO_GEOMETRY_CUDF_TYPE_BINARY | CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
                )
                || geometry_view.offsets.is_null()
                || (geometry_view.offsets as usize) % geometry_view.offset_width as usize != 0
                || geometry_view.offsets_bytes
                    != table_info
                        .row_count
                        .checked_add(1)
                        .and_then(|count| count.checked_mul(u64::from(geometry_view.offset_width)))
                        .ok_or_else(|| {
                            NativeGroupedRequestError::contract(
                                "decode projected WKB",
                                "WKB offset extent overflows",
                            )
                        })?
            {
                return Err(NativeGroupedRequestError::contract(
                    "decode projected WKB",
                    "geometry projection is not an explicitly decoded device-resident Parquet binary column",
                ));
            }

            let geometry_version = context.identity()?;
            let decode = geometry_srids[index];
            let validity_encoding = match geometry_view.validity.encoding {
                CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID => {
                    CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID
                }
                CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0 => {
                    CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP
                }
                _ => {
                    return Err(NativeGroupedRequestError::contract(
                        "decode projected WKB",
                        "scanner returned a non-Arrow validity encoding",
                    ))
                }
            };
            let mut report = CugeoGeometryCudaCudaWkbDecodeReport::default();
            let wkb = CugeoGeometryCudaCudaWkbColumnDesc {
                kind: geometry_kind,
                flags: wkb_flags,
                rows: table_info.row_count,
                payload_bytes: geometry_view.chars_bytes,
                payload: geometry_view.chars,
                offsets: geometry_view.offsets,
                offsets_bytes: geometry_view.offsets_bytes,
                validity: geometry_view.validity.data.cast(),
                validity_bytes: geometry_view.validity.byte_length,
                validity_bit_offset: geometry_view.validity.bit_offset,
                validity_encoding,
                identity: CugeoGeometryCudaGeometryIdentity {
                    hi: geometry_version.hi,
                    lo: geometry_version.lo,
                    assurance_hi: 0,
                    assurance_lo: 0,
                    assurance: CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,
                    srid: decode.identity(),
                    srid_mode: if native {
                        srid_mode
                    } else {
                        cugeo_geometry_cuda::raw::SRID_UNIFORM
                    },
                },
                cuda_context: geometry_view.cuda.cuda_context as *mut c_void,
                producer_stream: geometry_view.cuda.producer_handle as *mut c_void,
                device_ordinal: geometry_view.cuda.device_ordinal,
                declared_family_mask: if native {
                    geometry_projection.declared_family_mask()
                } else {
                    0
                },
                // The decode fails closed on any invalid row; the host report
                // names the failing row and family, so no device per-row
                // outputs are requested.
                row_status: ptr::null_mut(),
                row_status_bytes: 0,
                row_srid: ptr::null_mut(),
                row_srid_bytes: 0,
                report: &mut report,
                ..CugeoGeometryCudaCudaWkbColumnDesc::new()
            };
            let mut geometry_raw = ptr::null_mut();
            let mut geometry_info = CugeoGeometryCudaGeometryInfo::default();
            let admit = projection.admits_malformed_rows(geometry_projection);
            let mut rejections = CugeoGeometryCudfDecodeRejections::new();
            diagnostic = new_diagnostic();
            // SAFETY: every borrowed scanner buffer remains immutable and live
            // through this blocking same-image decode call; outputs are initialized.
            let decode_start = std::time::Instant::now();
            let status = unsafe {
                (self.image.symbols.context_decode_wkb_device)(
                    context.raw,
                    &wkb,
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
                    &mut diagnostic,
                )
            };
            // The decoder names a row of the table it decoded; a range or
            // filtered read starts elsewhere in the dataset.
            let dataset_row = |row: u64| match (&range, &filtered) {
                (Some(range), _) => range.first_row.checked_add(row),
                (None, Some(domain)) => usize::try_from(row)
                    .ok()
                    .and_then(|row| domain.source_rows.get(row).copied()),
                (None, None) => Some(row),
            };
            if let Err(error) = check_status(
                "cugeo_geometry_cudf_context_decode_wkb_device",
                status,
                &diagnostic,
            ) {
                let error = error.map_detail(|detail| dataset_row_diagnostic(detail, dataset_row));
                if let Some(refusal) =
                    error.unadmitted_malformed_record(projection, geometry_projection)
                {
                    return Err(refusal);
                }
                if error.status != Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) {
                    return Err(error);
                }
                // A family the role's decoder rejects is a DataContract
                // violation when the column declares a family set without
                // it, and NotExecutable otherwise. The
                // decode report names the observed families and the row.
                let declared = geometry_projection.declared_family_mask();
                let failure = decode_failure_families(&report);
                if let Some((observed, row)) =
                    failure.filter(|(observed, _)| declared != 0 && observed & !declared != 0)
                {
                    return Err(NativeGroupedRequestError {
                        operation: "cugeo_geometry_cudf_context_decode_wkb_device",
                        status: Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_DATA_CONTRACT),
                        observed_family_refusal: false,
                        refuted: None,
                        capability_gap: false,
                        conflicting_library: None,
                        bare_detail: false,
                        exhausted_device: false,
                        input_row_rejected: false,
                        detail: format!(
                            "{}: {}",
                            data_contract_detail(
                                projection.relation().as_str(),
                                &geometry_source_field.name,
                                declared,
                                observed,
                                dataset_row(row),
                            ),
                            error.detail
                        ),
                    });
                }
                // A decode kind that excludes the family the data shows
                // refuses the side the plan chose for this column.
                let refused = failure
                    .filter(|_| geometry_kind != CUGEO_GEOMETRY_CUDA_ANY)
                    .map(|(observed, _)| observed);
                let excluded_family = refused.is_some();
                let family = failure.map_or("unsupported".to_owned(), |(observed, _)| {
                    family_names(observed)
                });
                let row = failure.and_then(|(_, row)| dataset_row(row));
                let mut error = error.map_detail(|detail| {
                    decode_not_executable_detail(
                        detail,
                        projection.relation().as_str(),
                        &geometry_source_field.name,
                        geometry_projection.consumer(),
                        geometry_kind,
                        &family,
                        row,
                    )
                });
                error.observed_family_refusal = excluded_family;
                error.refuted = refused.map(|family| crate::file_query::RefutedFamily {
                    axes_mask: 0,
                    input: projection.relation().as_str().to_owned(),
                    column: geometry_source_field.name.clone(),
                    family,
                });
                return Err(error);
            }
            if profile {
                eprintln!(
                    "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"wkb_decode\",\"input\":\"{}\",\"field\":\"{}\",\"rows\":{},\"payload_bytes\":{},\"offset_width\":{},\"elapsed_ms\":{:.3}}}",
                    projection.relation().as_str(),
                    geometry_source_field.name,
                    table_info.row_count,
                    geometry_view.chars_bytes,
                    geometry_view.offset_width,
                    query_profile_stage_ms(decode_start),
                );
            }
            if geometry_raw.is_null() {
                return Err(NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_context_decode_wkb_device",
                    "native success returned a null geometry handle",
                ));
            }
            let geometry = NativeGeometry {
                image: Arc::clone(&self.image),
                raw: geometry_raw,
            };
            let srid = decoded_srid(decode, wkb.identity.srid_mode, &report);
            let rejections = DecodedRejections::take(
                &self.image,
                "cugeo_geometry_cudf_context_decode_wkb_device",
                &rejections,
                &dataset_row,
            )?;
            check_decoded(
                projection,
                geometry_projection,
                geometry_kind,
                table_info.row_count,
                geometry_version,
                srid,
                Some(&report),
                report.family_mask,
                &geometry_info,
                &dataset_row,
            )?;
            let geometry = Arc::new(geometry);
            // A geometry with rejected rows is this query's only: a prepared
            // object would serve it to a query that must fail on them.
            let materialize = materialize.filter(|_| rejections.is_none());
            let prepared_owner = match materialize {
                Some(id) => context.materialize_prepared(
                    id,
                    parquet_source.as_deref(),
                    &geometry,
                    &geometry_info,
                    Some(&report),
                    report.family_mask,
                    geometry_kind,
                    decode,
                    geometry_projection.policy(),
                    geometry_projection.preserves_geography_axes(),
                )?,
                None => None,
            };
            decoded.push(DecodedGeometry {
                ordinal: geometry_ordinal,
                geometry,
                info: geometry_info,
                version: geometry_version,
                srid,
                prepared_owner,
                rejections,
            });
        }
        // Decoding is blocking and the decoded geometry owns its coordinates,
        // so the scanner's WKB bytes have no further consumer. Free them
        // while this handle is still the scanner's only reference (before the
        // alias owner retains it), so a resident region input keeps only
        // decoded geometry and each streamed chunk drops its WKB before
        // execution.
        let release_start = std::time::Instant::now();
        let mut released_bytes = 0_u64;
        // A WKB column some Read reads raw stays, beside its geometry. The
        // scanner numbers its columns without the omitted one.
        let released: Vec<u64> = if release_decoded_wkb {
            projection
                .geometries()
                .iter()
                .zip(&decoded)
                .filter(|(geometry, decoded)| {
                    !geometry.keeps_wkb()
                        && !omitted.contains(&decoded.ordinal)
                        && geometry.encoding()
                            != crate::planning::GeometrySourceEncoding::NativeGeometry
                })
                .map(|(_, decoded)| views[decoded.ordinal].ordinal)
                .collect()
        } else {
            Vec::new()
        };
        let released_columns = released.len();
        for scanner_ordinal in &released {
            let mut released = 0_u64;
            diagnostic = new_diagnostic();
            // SAFETY: the scanner table is live and uniquely owned here; no
            // view of this column is used after the decode returned.
            let status = unsafe {
                (self.image.symbols.table_release_column_storage)(
                    scanner.raw,
                    *scanner_ordinal,
                    &mut released,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_table_release_column_storage",
                status,
                &diagnostic,
            )?;
            released_bytes = released_bytes.saturating_add(released);
        }
        let retained_bytes = if released_columns == 0 {
            table_info.owned_device_bytes
        } else {
            let mut retained_info = self::table_info();
            diagnostic = new_diagnostic();
            // SAFETY: the scanner table and initialized output remain live.
            let status = unsafe {
                (self.image.symbols.table_get_info)(
                    scanner.raw,
                    &mut retained_info,
                    &mut diagnostic,
                )
            };
            check_status("cugeo_geometry_cudf_table_get_info", status, &diagnostic)?;
            if retained_info.row_count != table_info.row_count
                || retained_info.column_count != table_info.column_count
                || retained_info.table_version != table_info.table_version
                || retained_info.table_owner != table_info.table_owner
                || retained_info.row_domain_version != table_info.row_domain_version
                || retained_info.row_domain_owner != table_info.row_domain_owner
                || table_info.owned_device_bytes.checked_sub(released_bytes)
                    != Some(retained_info.owned_device_bytes)
            {
                return Err(NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_table_release_column_storage",
                    "releasing WKB storage changed the scanner identity or byte accounting",
                ));
            }
            if profile {
                eprintln!(
                    "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"wkb_release\",\"input\":\"{}\",\"columns\":{},\"released_bytes\":{},\"retained_bytes\":{},\"elapsed_ms\":{:.3}}}",
                    projection.relation().as_str(),
                    released_columns,
                    released_bytes,
                    retained_info.owned_device_bytes,
                    query_profile_stage_ms(release_start),
                );
            }
            retained_info.owned_device_bytes
        };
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

    /// Borrow the CUDA views of a CSV, Shapefile or FlatGeobuf scanner table
    /// whose columns are the projected fields at `ordinary`, in order. The
    /// result is indexed by projected field ordinal; other slots stay empty.
    /// Text and Binary views carry Int32 or Int64 offsets, both of which
    /// `import_scanned` reads.
    pub(super) fn borrow_scanner_views(
        &self,
        context: &NativeGroupedContext,
        projection: &GroupedInputProjection,
        scanner: &NativeScannerTable,
        table_info: &CugeoGeometryCudfTableInfo,
        ordinary: &[usize],
    ) -> Result<Vec<CugeoGeometryCudfTableCudaColumnView>, NativeGroupedRequestError> {
        let mut diagnostic = new_diagnostic();
        let mut views = vec![table_cuda_column_view(); projection.fields().len()];
        for (scanner_ordinal, &ordinal) in ordinary.iter().enumerate() {
            let field = &projection.fields()[ordinal];
            let mut info = table_column_info();
            // SAFETY: the scanner table and initialized output remain live.
            let status = unsafe {
                (self.image.symbols.table_get_column_info)(
                    scanner.raw,
                    scanner_ordinal as u64,
                    &mut info,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_table_get_column_info",
                status,
                &diagnostic,
            )?;
            if info.ordinal != scanner_ordinal as u64
                || u64::from(info.field_id) != scanner_ordinal as u64 + 1
                || borrowed_bytes(info.name)? != field.name.as_bytes()
                || info.nullable != u32::from(field.value_type.nullable)
            {
                return Err(NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_table_get_column_info",
                    format!("scanner schema differs at projected field {}", field.name),
                ));
            }
            let view = &mut views[ordinal];
            view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
            // SAFETY: as above; the view record is initialized.
            let status = unsafe {
                (self.image.symbols.table_borrow_column_cuda)(
                    scanner.raw,
                    scanner_ordinal as u64,
                    view,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_table_borrow_column_cuda",
                status,
                &diagnostic,
            )?;
            if view.ordinal != scanner_ordinal as u64
                || view.view_flags != CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS
                || view.row_count != table_info.row_count
                || view.source_type != info.source_type
                || view.logical_type != info.logical_type
                || view.type_digest != info.type_digest
                || view.cuda.cuda_context != context.info.cuda_context
                || view.cuda.context_identity != context.info.context_identity
                || view.cuda.producer_kind != CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM
            {
                return Err(NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_table_borrow_column_cuda",
                    format!(
                        "scanner CUDA view differs at projected field {}",
                        field.name
                    ),
                ));
            }
        }
        Ok(views)
    }

    /// Import a scanner table's ordinary columns (`views`, indexed by
    /// projected field ordinal) and the decoded geometry sidecars as the
    /// projected input table. The scanner stays alive through an alias owner.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn import_scanned(
        &self,
        context: &mut NativeGroupedContext,
        program: &NativeGroupedProgram,
        projection: &GroupedInputProjection,
        scanner: NativeScannerTable,
        table_info: &CugeoGeometryCudfTableInfo,
        views: &[CugeoGeometryCudfTableCudaColumnView],
        decoded: Vec<DecodedGeometry>,
        retained_bytes: u64,
    ) -> Result<GroupedLoadedInput<NativeGroupedTable>, NativeGroupedRequestError> {
        let mut diagnostic;
        let owner = self.create_scanner_owner(scanner)?;
        let table_version = table_info.table_version;
        let table_owner = table_info.table_owner;
        let row_domain_version = table_info.row_domain_version;
        let row_domain_owner = table_info.row_domain_owner;
        let mut columns = Vec::with_capacity(projection.fields().len());
        for (ordinal, field) in projection.fields().iter().enumerate() {
            let decoded_only = projection
                .geometries()
                .iter()
                .zip(&decoded)
                .any(|(geometry, decoded)| ordinal == decoded.ordinal && !geometry.keeps_wkb());
            if decoded_only {
                continue;
            }
            let view = &views[ordinal];
            let (logical_type, layout) = ordinary_column_mapping(projection, field)?;
            let native = program.field(projection.reads(), field.id, logical_type)?;
            if view.logical_type != logical_type
                || view.nullable != native.nullable
                || view.decimal_precision != native.decimal_precision
                || view.decimal_scale != native.decimal_scale
                || view.time_unit != native.time_unit
                || view.timestamp_adjusted_to_utc != native.timestamp_adjusted_to_utc
                || view.type_digest != native.type_digest
            {
                return Err(NativeGroupedRequestError::contract(
                    "import projected Parquet input",
                    format!("scanner type differs for projected field {}", field.name),
                ));
            }
            columns.push(CugeoGeometryCudfColumnDesc {
                field_id: native.id,
                logical_type: native.logical_type,
                decimal_precision: native.decimal_precision,
                decimal_scale: native.decimal_scale,
                time_unit: native.time_unit,
                timestamp_adjusted_to_utc: native.timestamp_adjusted_to_utc,
                type_digest: native.type_digest,
                nullable: native.nullable,
                residency: CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA,
                layout,
                field_name: bytes(&native.name),
                row_count: table_info.row_count,
                values: view.values,
                values_bytes: view.values_bytes,
                text_offset_width: view.offset_width,
                text_offsets: view.offsets.cast(),
                text_offsets_bytes: view.offsets_bytes,
                text_chars: view.chars,
                text_chars_bytes: view.chars_bytes,
                validity: view.validity,
                column_version: context.identity()?,
                column_owner: context.identity()?,
                storage_owner: owner.raw,
                cuda: &view.cuda,
                ..CugeoGeometryCudfColumnDesc::new()
            });
        }
        let table_desc = CugeoGeometryCudfTableDesc {
            input_id: bytes(projection.relation().as_str().as_bytes()),
            row_domain_name: bytes(projection.row_domain().as_bytes()),
            row_count: table_info.row_count,
            column_count: columns.len() as u64,
            columns: pointer_or_null(&columns),
            table_version,
            table_owner,
            row_domain_version,
            row_domain_owner,
            ..CugeoGeometryCudfTableDesc::new()
        };
        if query_profile_enabled() {
            let offsets_width = |text: bool, offset: usize| {
                columns
                    .iter()
                    .filter(|column| {
                        (column.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT) == text
                            && column.text_offset_width as usize == offset
                    })
                    .count()
            };
            let (int32, int64) = (size_of::<i32>(), size_of::<i64>());
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"table_import\",\"input\":\"{}\",\"rows\":{},\"columns\":{},\"text_int32_offsets_columns\":{},\"text_int64_offsets_columns\":{},\"binary_int32_offsets_columns\":{},\"binary_int64_offsets_columns\":{}}}",
                projection.relation().as_str(),
                table_info.row_count,
                columns.len(),
                offsets_width(true, int32),
                offsets_width(true, int64),
                offsets_width(false, int32),
                offsets_width(false, int64),
            );
        }
        diagnostic = new_diagnostic();
        let declarations = projection
            .wkb_declarations()
            .iter()
            .filter(|(field, _)| columns.iter().any(|column| column.field_id == field.0))
            .map(
                |(field, mask)| CugeoGeometryCudfProviderWkbDeclarationDesc {
                    field_id: field.0,
                    declared_family_mask: *mask,
                    ..CugeoGeometryCudfProviderWkbDeclarationDesc::new()
                },
            )
            .collect::<Vec<_>>();
        let raw = if projection.geometries().is_empty() {
            let provider = CugeoGeometryCudfProviderSpatialTableDesc {
                table: &table_desc,
                wkb_declaration_count: declarations.len() as u64,
                wkb_declarations: pointer_or_null(&declarations),
                ..CugeoGeometryCudfProviderSpatialTableDesc::new()
            };
            import_projected_table(
                self.image.symbols.table_import,
                self.image.symbols.provider_spatial_table_import,
                context.raw,
                &table_desc,
                (!declarations.is_empty()).then_some(&provider),
                &mut diagnostic,
            )?
        } else {
            let decoded_cuda = CugeoGeometryCudfCudaAccess {
                device_ordinal: context.info.device_ordinal,
                producer_kind: CUGEO_GEOMETRY_CUDF_PRODUCER_READY,
                cuda_context: context.info.cuda_context,
                producer_handle: 0,
                context_identity: context.info.context_identity,
                producer_identity: CugeoGeometryCudfIdentity::ZERO,
                ..CugeoGeometryCudfCudaAccess::new()
            };
            let geometry_fields = projection
                .geometries()
                .iter()
                .zip(&decoded)
                .map(|(geometry_projection, decoded)| {
                    let ordinal = &decoded.ordinal;
                    let geometry_value_type = specialized_geometry_type(
                        geometry_projection,
                        decoded.info.family_mask,
                        if decoded.info.rows == 0 {
                            CUGEO_GEOMETRY_CUDA_AXES_MASK_XY
                        } else {
                            decoded.info.axes_mask
                        },
                    )?;
                    Ok(NativeField {
                        id: geometry_projection.field().0,
                        logical_type: if matches!(
                            geometry_value_type.data,
                            cugeo_geometry_plan::DataType::Geography(_)
                        ) {
                            CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
                        } else {
                            CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
                        },
                        decimal_precision: 0,
                        decimal_scale: 0,
                        time_unit: CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
                        timestamp_adjusted_to_utc:
                            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
                        nullable: u32::from(geometry_value_type.nullable),
                        name: projection.fields()[*ordinal].name.as_bytes().to_vec(),
                        type_digest: crate::data::c_abi::value_type_digest(&geometry_value_type)
                            .map_err(|error| {
                                NativeGroupedRequestError::contract(
                                    "geometry type digest",
                                    error.to_string(),
                                )
                            })?,
                    })
                })
                .collect::<Result<Vec<_>, NativeGroupedRequestError>>()?;
            let geometry_owners = decoded
                .iter()
                .map(|decoded| match decoded.prepared_owner {
                    Some(owner) => Ok(owner),
                    None => context.identity(),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let geometry_sidecars = geometry_fields
                .iter()
                .zip(&decoded)
                .zip(&geometry_owners)
                .zip(projection.geometries())
                .map(
                    |(((geometry_field, decoded), geometry_owner), geometry_projection)| {
                        CugeoGeometryCudfProviderGeometrySidecarDesc {
                            field_id: geometry_field.id,
                            logical_type: geometry_field.logical_type,
                            decimal_precision: geometry_field.decimal_precision,
                            decimal_scale: geometry_field.decimal_scale,
                            time_unit: geometry_field.time_unit,
                            timestamp_adjusted_to_utc: geometry_field.timestamp_adjusted_to_utc,
                            nullable: geometry_field.nullable,
                            layout: CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
                            field_name: bytes(&geometry_field.name),
                            type_digest: geometry_field.type_digest,
                            family_mask: if decoded.info.family_mask == 0 {
                                geometry_projection.declared_family_mask()
                            } else {
                                decoded.info.family_mask
                            },
                            axes: match decoded.info.axes_mask {
                                cugeo_geometry_cuda::raw::AXES_MASK_XYZ => {
                                    CUGEO_GEOMETRY_CUDF_AXES_XYZ
                                }
                                cugeo_geometry_cuda::raw::AXES_MASK_XYM => {
                                    CUGEO_GEOMETRY_CUDF_AXES_XYM
                                }
                                cugeo_geometry_cuda::raw::AXES_MASK_XYZM => {
                                    CUGEO_GEOMETRY_CUDF_AXES_XYZM
                                }
                                0 | CUGEO_GEOMETRY_CUDA_AXES_MASK_XY => CUGEO_GEOMETRY_CUDF_AXES_XY,
                                _ => CUGEO_GEOMETRY_CUDF_AXES_ANY,
                            },
                            srid: decoded.srid,

                            row_count: table_info.row_count,
                            provider_object: decoded.geometry.raw.cast(),

                            provider_object_kind: CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY,
                            provider_object_version: 1,
                            provider_identity: self.spatial.component_digest,
                            qualification_identity: self.spatial.qualification_digest,
                            geometry_version: decoded.version,
                            geometry_owner: *geometry_owner,
                            row_domain_version,
                            row_domain_owner,
                            storage_owner: owner.raw,
                            cuda: &decoded_cuda,
                            rejected: decoded
                                .rejections
                                .as_ref()
                                .map_or(ptr::null(), |rejections| rejections.mask),
                            rejected_bytes: decoded
                                .rejections
                                .as_ref()
                                .map_or(0, |rejections| rejections.bytes),
                            rejection_status: decoded
                                .rejections
                                .as_ref()
                                .map_or(CUGEO_GEOMETRY_CUDF_SUCCESS, |rejections| {
                                    rejections.status
                                }),
                            rejection_encoding: decoded
                                .rejections
                                .as_ref()
                                .map_or(CUGEO_GEOMETRY_CUDF_REJECTION_UNIFORM, |rejections| {
                                    rejections.encoding
                                }),
                            rejection_message: decoded.rejections.as_ref().map_or(
                                CugeoGeometryCudfBytes {
                                    data: ptr::null(),
                                    size: 0,
                                },
                                |rejections| bytes(&rejections.message),
                            ),
                            ..CugeoGeometryCudfProviderGeometrySidecarDesc::new()
                        }
                    },
                )
                .collect::<Vec<_>>();
            let provider = CugeoGeometryCudfProviderSpatialTableDesc {
                table: &table_desc,
                geometry_count: geometry_sidecars.len() as u64,
                geometries: pointer_or_null(&geometry_sidecars),
                wkb_declaration_count: declarations.len() as u64,
                wkb_declarations: pointer_or_null(&declarations),
                ..CugeoGeometryCudfProviderSpatialTableDesc::new()
            };
            import_projected_table(
                self.image.symbols.table_import,
                self.image.symbols.provider_spatial_table_import,
                context.raw,
                &table_desc,
                Some(&provider),
                &mut diagnostic,
            )?
        };
        Ok(NativeGroupedTable {
            image: Arc::clone(&self.image),
            raw,
            input_id: projection.relation().as_str().as_bytes().to_vec(),
            read_ids: projection
                .reads()
                .iter()
                .map(|read| u64::from(read.0))
                .collect(),
            table_version,
            table_owner,
            input_bytes: retained_bytes,
            geometry_occurrences: None,
        })
        .map(|table| {
            GroupedLoadedInput::new(
                table,
                projection.relation().clone(),
                projection.reads().to_vec(),
                projection.row_domain(),
                table_info.row_count,
                projection.fields().to_vec(),
            )
        })
    }

    fn create_scanner_owner(
        &self,
        scanner: NativeScannerTable,
    ) -> Result<NativeExternalOwner, NativeGroupedRequestError> {
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the scanner table and output are live. On success the native
        // alias owner independently retains the scanner table and authenticates
        // its borrowed CUDA spans as already-accounted input residency.
        let status = unsafe {
            (self.image.symbols.table_create_alias_owner)(scanner.raw, &mut raw, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_table_create_alias_owner",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_table_create_alias_owner"));
        }
        Ok(NativeExternalOwner {
            image: Arc::clone(&self.image),
            raw,
        })
    }
}

/// One decoded geometry column of a projected load, imported as a sidecar of
/// the field at projection ordinal `ordinal`.
pub(super) struct DecodedGeometry {
    pub(super) ordinal: usize,
    pub(super) geometry: Arc<NativeGeometry>,
    pub(super) info: CugeoGeometryCudaGeometryInfo,
    pub(super) version: CugeoGeometryCudfIdentity,
    pub(super) srid: i32,
    /// The identity of the prepared geometry object whose geometry this is:
    /// the sidecar's geometry owner, which binds the object natively.
    pub(super) prepared_owner: Option<CugeoGeometryCudfIdentity>,
    /// The rows the decode admitted as NULL rows, or `None`.
    pub(super) rejections: Option<DecodedRejections>,
}

/// The rows a decode under `CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED` admitted as NULL
/// rows (`cugeo_geometry_cudf_decode_rejections`), carried to the import as the
/// sidecar's rejection fields: the device mask of `bytes` bytes, live while
/// `owner` is held, the status, and the message with its row numbers
/// rewritten to dataset rows.
pub(super) struct DecodedRejections {
    pub(super) mask: *const u8,
    pub(super) bytes: u64,
    pub(super) status: i32,
    pub(super) encoding: u32,
    pub(super) message: Vec<u8>,
    _owner: NativeExternalOwner,
}

impl DecodedRejections {
    /// The rejections `record` of `operation` reports, taking its owner
    /// reference; `None` when it reports no rejected row.
    pub(super) fn take(
        image: &Arc<LoadedImage>,
        operation: &'static str,
        record: &CugeoGeometryCudfDecodeRejections,
        dataset_row: &dyn Fn(u64) -> Option<u64>,
    ) -> Result<Option<Self>, NativeGroupedRequestError> {
        let owner = (!record.rejected_owner.is_null()).then(|| NativeExternalOwner {
            image: Arc::clone(image),
            raw: record.rejected_owner,
        });
        if record.encoding > CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS {
            return Err(NativeGroupedRequestError::contract(
                operation,
                "unknown rejection encoding",
            ));
        }
        if record.rejected_rows == 0 && owner.is_none() {
            return Ok(None);
        }
        let Some(owner) = owner.filter(|_| {
            record.rejected_rows != 0
                && !record.rejected.is_null()
                && record.status != CUGEO_GEOMETRY_CUDF_SUCCESS
                && record.encoding <= CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS
        }) else {
            return Err(NativeGroupedRequestError::contract(
                operation,
                "rejected rows that disagree with their mask, owner or status",
            ));
        };
        let message = record
            .message
            .iter()
            .take_while(|byte| **byte != 0)
            .map(|byte| byte.to_ne_bytes()[0])
            .collect::<Vec<_>>();
        let message = dataset_row_diagnostic(&String::from_utf8_lossy(&message), dataset_row);
        Ok(Some(Self {
            mask: record.rejected,
            bytes: record.rejected_bytes,
            status: record.status,
            encoding: record.encoding,
            message: message.into_bytes(),
            _owner: owner,
        }))
    }
}

impl DecodedGeometry {
    pub(super) fn new(
        ordinal: usize,
        geometry: NativeGeometry,
        info: CugeoGeometryCudaGeometryInfo,
        version: CugeoGeometryCudfIdentity,
        srid: i32,
        rejections: Option<DecodedRejections>,
    ) -> Self {
        Self {
            ordinal,
            geometry: Arc::new(geometry),
            info,
            version,
            srid,
            prepared_owner: None,
            rejections,
        }
    }
}

/// The SRID of a geometry decoded under `decode` whose report is `report`:
/// 0 for per-value storage, otherwise the declaration or decoded records' one
/// SRID (0 when none decoded).
fn decoded_srid(
    decode: DecodeSrid,
    mode: u8,
    report: &CugeoGeometryCudaCudaWkbDecodeReport,
) -> i32 {
    if mode == cugeo_geometry_cuda::raw::SRID_PER_VALUE {
        return 0;
    }
    match decode {
        DecodeSrid::Declared(srid) => srid,
        DecodeSrid::Records if report.srid_min <= report.srid_max => report.srid_min,
        DecodeSrid::Records => 0,
    }
}

/// The WKB decode kind of a geometry projection's role.
pub(super) fn geometry_decode_kind(role: crate::grouped_request::GroupedInputRole) -> u32 {
    match role {
        crate::grouped_request::GroupedInputRole::Points => CUGEO_GEOMETRY_CUDA_POINT,
        crate::grouped_request::GroupedInputRole::Regions => CUGEO_GEOMETRY_CUDA_REGION,
        crate::grouped_request::GroupedInputRole::Any => CUGEO_GEOMETRY_CUDA_ANY,
    }
}

/// The projection ordinal of geometry projection `geometry`'s field.
fn projected_ordinal(
    projection: &GroupedInputProjection,
    geometry: usize,
) -> Result<usize, NativeGroupedRequestError> {
    let field = projection.geometries()[geometry].field();
    projection
        .fields()
        .iter()
        .position(|projected| projected.id == field)
        .ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "load projected Parquet input",
                "geometry field is absent from the exact projection",
            )
        })
}

/// The checks a decoded geometry column passes before it is imported, from
/// its decode report and geometry record: the axes and families the
/// projection's consumer executes, the column's declared families, and the
/// projected WKB contract. `dataset_row` maps a decoded row to its dataset
/// row for diagnostics.
#[allow(clippy::too_many_arguments)]
fn check_decoded(
    projection: &GroupedInputProjection,
    geometry_projection: &crate::grouped_request::GroupedGeometryProjection,
    geometry_kind: u32,
    rows: u64,
    geometry_version: CugeoGeometryCudfIdentity,
    srid: i32,
    report: Option<&CugeoGeometryCudaCudaWkbDecodeReport>,
    present_families: u32,
    geometry_info: &CugeoGeometryCudaGeometryInfo,
    dataset_row: &dyn Fn(u64) -> Option<u64>,
) -> Result<(), NativeGroupedRequestError> {
    let column = projection
        .fields()
        .iter()
        .find(|field| field.id == geometry_projection.field())
        .map_or("", |field| field.name.as_str());
    // MultiPoint and MultiLineString decode, but no operation executes
    // them: NotExecutable, as when the decoder rejected them, unless the
    // column's declared families exclude them (DataContract, reported by
    // the family check below).
    let declared = geometry_projection.declared_family_mask();
    let observed = geometry_info.family_mask;
    let original_axes = report.map_or(geometry_info.axes_mask, |report| report.axes_mask);
    if geometry_projection.checked_point_xy()
        && (present_families & !crate::data::c_abi::CUGEO_GEOMETRY_CUDF_FAMILY_POINT != 0
            || original_axes & !CUGEO_GEOMETRY_CUDA_AXES_MASK_XY != 0)
    {
        let mut error = NativeGroupedRequestError::not_executable(
            "decode projected WKB",
            "checked XY Point observation refuted",
        );
        error.observed_family_refusal = true;
        error.refuted = Some(crate::file_query::RefutedFamily {
            input: projection.relation().as_str().to_owned(),
            column: column.to_owned(),
            family: present_families,
            axes_mask: original_axes,
        });
        return Err(error);
    }
    if let Some(detail) = (!geometry_projection.preserves_geography_axes())
        .then(|| {
            projected_m_detail(
                report.map_or(geometry_info.axes_mask, |r| r.axes_mask),
                geometry_projection.consumer(),
            )
            .or_else(|| {
                projected_axes_detail(
                    report.map_or(geometry_info.axes_mask, |r| r.axes_mask),
                    geometry_projection.keeps_axes(),
                )
            })
        })
        .flatten()
    {
        return Err(NativeGroupedRequestError::not_executable(
            "decode projected WKB",
            format!(
                "relation {} column {column}: {detail}",
                projection.relation().as_str(),
            ),
        ));
    }
    if let Some((family, detail)) =
        decode_only_family_detail(observed, geometry_projection.consumer())
            .filter(|_| declared == 0 || observed & !declared == 0)
    {
        return Err(NativeGroupedRequestError {
            operation: "cugeo_geometry_cudf_context_decode_wkb_device",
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
                column,
                geometry_projection.consumer(),
                geometry_kind,
                family,
                None,
            ),
        });
    }
    // Present rows outside the declared families decoded (CUGEO_GEOMETRY_CUDA_ANY lays a
    // column mixing Points and regions out together): a DataContract
    // violation naming such a row from the report.
    if declared != 0 && present_families & !declared != 0 {
        return Err(NativeGroupedRequestError {
            operation: "cugeo_geometry_cuda_geometry_get_info",
            status: Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_DATA_CONTRACT),
            observed_family_refusal: false,
            refuted: None,
            capability_gap: false,
            conflicting_library: None,
            bare_detail: false,
            exhausted_device: false,
            input_row_rejected: false,
            detail: data_contract_detail(
                projection.relation().as_str(),
                column,
                declared,
                present_families,
                report
                    .and_then(|r| undeclared_family_row(r, declared))
                    .and_then(dataset_row),
            ),
        });
    }
    // The report's family mask covers the present rows only; the geometry's
    // reports the layout default for an all-NULL column.
    validate_decoded_geometry(
        projection,
        geometry_projection,
        geometry_kind,
        rows,
        geometry_version,
        srid,
        present_families,
        geometry_info,
    )
}

#[cfg(test)]
mod srid_tests {
    use super::*;

    #[test]
    fn positive_record_labels_keep_per_value_identity_unconstrained() {
        let report = CugeoGeometryCudaCudaWkbDecodeReport {
            srid_min: 4326,
            srid_max: 4326,
            ..Default::default()
        };
        assert_eq!(
            decoded_srid(
                DecodeSrid::Records,
                cugeo_geometry_cuda::raw::SRID_PER_VALUE,
                &report
            ),
            0
        );
        assert_eq!(
            decoded_srid(
                DecodeSrid::Records,
                cugeo_geometry_cuda::raw::SRID_UNIFORM,
                &report
            ),
            4326
        );
    }
}
