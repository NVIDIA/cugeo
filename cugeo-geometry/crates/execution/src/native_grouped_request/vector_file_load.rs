// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Loading a projected Shapefile, FlatGeobuf or GeoJSON input (host record
//! read, device geometry decode) into the shared scanner import.

use super::*;

enum VectorFileSource {
    Shapefile(Rc<NativeShapefileSourceHandle>),
    GeoJson(Rc<NativeGeoJsonSourceHandle>),
}

impl VectorFileSource {
    fn operations(&self) -> (&'static str, &'static str) {
        match self {
            Self::Shapefile(_) => (
                "cugeo_geometry_cudf_shapefile_source_read",
                "cugeo_geometry_cudf_shapefile_source_decode_geometry",
            ),
            Self::GeoJson(_) => (
                "cugeo_geometry_cudf_geojson_source_read",
                "cugeo_geometry_cudf_geojson_source_decode_geometry",
            ),
        }
    }
}

impl NativeGroupedRequestRuntime {
    /// Read projected Shapefile or GeoJSON attributes and decode requested
    /// geometry through the retained native source. Geometry has a Binary
    /// SQL surface for Shapefile and a typed Geometry surface for GeoJSON.
    pub(super) fn load_vector_file_projected(
        &self,
        context: &mut NativeGroupedContext,
        program: &NativeGroupedProgram,
        source: &crate::source::BoundParquetSource,
        projection: &GroupedInputProjection,
    ) -> Result<GroupedLoadedInput<NativeGroupedTable>, NativeGroupedRequestError> {
        if projection.row_filter().is_some() {
            return Err(NativeGroupedRequestError::not_executable(
                "load projected vector input",
                format!(
                    "relation {} is a vector file source without scan-filter pushdown",
                    projection.relation().as_str()
                ),
            ));
        }
        let path = source_path(source, "load projected vector input")?;
        let handle = match source.format() {
            Some(crate::source::LocalFileFormat::Shapefile) => {
                VectorFileSource::Shapefile(self.shapefile_source(context, path)?)
            }
            Some(
                format @ (crate::source::LocalFileFormat::GeoJson
                | crate::source::LocalFileFormat::GeoJsonSeq),
            ) => VectorFileSource::GeoJson(self.geojson_source(context, path, format)?),
            _ => {
                return Err(NativeGroupedRequestError::contract(
                    "load projected vector input",
                    "this source has no vector read/decode pair",
                ))
            }
        };
        let (read_operation, decode_operation) = handle.operations();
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
                            "load projected vector input",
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
        // the complete synchronous read.
        let status = unsafe {
            match &handle {
                VectorFileSource::Shapefile(handle) => (self.image.symbols.shapefile_source_read)(
                    handle.raw,
                    &descriptor,
                    &mut raw,
                    &mut diagnostic,
                ),
                VectorFileSource::GeoJson(handle) => (self.image.symbols.geojson_source_read)(
                    handle.raw,
                    &descriptor,
                    &mut raw,
                    &mut diagnostic,
                ),
            }
        };
        check_status(read_operation, status, &diagnostic)?;
        if raw.is_null() {
            return Err(null_success(read_operation));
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
                "vector scanner table has a mismatched column count or zero identity",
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
            let geometry_version = context.identity()?;
            let srid = geometry_srid(geometry_projection.value_type())?;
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
            let admit = projection.admits_malformed_rows(geometry_projection);
            let mut rejections = CugeoGeometryCudfDecodeRejections::new();
            diagnostic = new_diagnostic();
            // SAFETY: the source handle, identity and outputs stay live through
            // this blocking decode.
            let status = unsafe {
                match &handle {
                    VectorFileSource::Shapefile(handle) => {
                        (self.image.symbols.shapefile_source_decode_geometry)(
                            handle.raw,
                            geometry_kind,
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
                            &mut diagnostic,
                        )
                    }
                    VectorFileSource::GeoJson(handle) => {
                        (self.image.symbols.geojson_source_decode_geometry)(
                            handle.raw,
                            geometry_kind,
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
                            &mut diagnostic,
                        )
                    }
                }
            };
            if let Err(error) = check_status(decode_operation, status, &diagnostic) {
                if let Some(refusal) =
                    error.unadmitted_malformed_record(projection, geometry_projection)
                {
                    return Err(refusal);
                }
                if error.status != Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) {
                    return Err(error);
                }
                let declared = geometry_projection.declared_family_mask();
                let family = if declared == 0 {
                    "unsupported".to_owned()
                } else {
                    family_names(declared)
                };
                let mut error = error.map_detail(|detail| {
                    decode_not_executable_detail(
                        detail,
                        projection.relation().as_str(),
                        &field.name,
                        geometry_projection.consumer(),
                        geometry_kind,
                        &family,
                        None,
                    )
                });
                error.observed_family_refusal = geometry_kind != CUGEO_GEOMETRY_CUDA_ANY;
                error.refuted = refuted_family(projection, &field.name, geometry_kind, declared);
                return Err(error);
            }
            if geometry_raw.is_null() {
                return Err(null_success(decode_operation));
            }
            let geometry = NativeGeometry {
                image: Arc::clone(&self.image),
                raw: geometry_raw,
            };
            // The decode names a live row, a row of the table it decoded.
            let rejections =
                DecodedRejections::take(&self.image, decode_operation, &rejections, &Some)?;
            if geometry_info.axes_mask & !CUGEO_GEOMETRY_CUDA_AXES_MASK_XY != 0 {
                return Err(NativeGroupedRequestError::not_executable(
                    "decode projected vector geometry",
                    format!(
                        "relation {} column {} has Z or M ordinates; only XY geometry executes",
                        projection.relation().as_str(),
                        field.name
                    ),
                ));
            }
            // As for WKB: MultiPoint and MultiLineString decode, but no
            // operation executes them (NotExecutable), unless the column's
            // declared families exclude them (DataContract, reported by the
            // family check below).
            let declared = geometry_projection.declared_family_mask();
            let observed = geometry_info.family_mask;
            if let Some((family, detail)) =
                decode_only_family_detail(observed, geometry_projection.consumer())
                    .filter(|_| declared == 0 || observed & !declared == 0)
            {
                return Err(NativeGroupedRequestError {
                    operation: decode_operation,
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

    /// Stage projected attributes and source-owned geometry once and import
    /// their shared row map. FileGDB accepts live-row ranges; FlatGeobuf may
    /// prune its R-tree by the planned envelope.
    pub(super) fn load_staged_vector_projected(
        &self,
        context: &mut NativeGroupedContext,
        program: &NativeGroupedProgram,
        source: &crate::source::BoundParquetSource,
        projection: &GroupedInputProjection,
        range: Option<CugeoGeometryCudfParquetRowRange>,
    ) -> Result<GroupedLoadedInput<NativeGroupedTable>, NativeGroupedRequestError> {
        if projection.row_filter().is_some() {
            return Err(NativeGroupedRequestError::not_executable(
                "load projected vector input",
                format!(
                    "relation {} has no source scan-filter pushdown",
                    projection.relation().as_str()
                ),
            ));
        }
        let path = source_path(source, "load projected vector input")?;
        let filegdb = source.format() == Some(crate::source::LocalFileFormat::FileGdb);
        let geopackage = source.format() == Some(crate::source::LocalFileFormat::GeoPackage);
        let kml = source.format() == Some(crate::source::LocalFileFormat::Kml);
        let osm_pbf = source.format() == Some(crate::source::LocalFileFormat::OsmPbf);
        let kml_source = if kml {
            Some(self.kml_source(
                context,
                path,
                source.layer().map_or("", |o| o.layer.as_str()),
            )?)
        } else {
            None
        };
        let geopackage_source = if geopackage {
            Some(self.geopackage_source(
                context,
                path,
                source.layer().map_or("", |o| o.layer.as_str()),
            )?)
        } else {
            None
        };
        let osm_pbf_source = if osm_pbf {
            Some(self.osm_pbf_source(
                context,
                path,
                source.layer().map_or("", |o| o.layer.as_str()),
            )?)
        } else {
            None
        };
        let fgdb = if filegdb {
            let options = source.layer().ok_or_else(|| {
                NativeGroupedRequestError::contract(
                    "load FileGDB input",
                    "an explicit logical layer is required",
                )
            })?;
            Some(self.filegdb_source(context, path, &options.layer)?)
        } else {
            None
        };
        let fgb = if filegdb || kml || geopackage || osm_pbf {
            None
        } else {
            Some(self.flatgeobuf_source(context, path)?)
        };
        let operation = if osm_pbf {
            "cugeo_geometry_cudf_osm_pbf_source_read"
        } else if geopackage {
            "cugeo_geometry_cudf_geopackage_source_read"
        } else if kml {
            "cugeo_geometry_cudf_kml_source_read"
        } else if filegdb {
            "cugeo_geometry_cudf_filegdb_source_read"
        } else {
            "cugeo_geometry_cudf_flatgeobuf_source_read"
        };
        let filegdb_selection = range.map(|range| CugeoGeometryCudfFilegdbSelection {
            first_row: range.first_row,
            row_count: range.row_count,
            ..CugeoGeometryCudfFilegdbSelection::new()
        });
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
                            "load projected vector input",
                            "geometry field is absent from the exact projection",
                        )
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // FlatGeobuf's prune names its indexed geometry field.
        let prune = projection.bbox_prune().filter(|prune| {
            projection
                .geometries()
                .iter()
                .any(|geometry| geometry.field() == prune.field())
        });
        let selection = match prune {
            Some(prune) => {
                let [min_x, min_y, max_x, max_y] = prune.envelope();
                CugeoGeometryCudfFlatGeobufSelection {
                    kind: CUGEO_GEOMETRY_CUDF_FLATGEOBUF_SELECT_BBOX,
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                    ..CugeoGeometryCudfFlatGeobufSelection::new()
                }
            }
            None => CugeoGeometryCudfFlatGeobufSelection {
                kind: CUGEO_GEOMETRY_CUDF_FLATGEOBUF_SELECT_ALL,
                min_x: 0.0,
                min_y: 0.0,
                max_x: 0.0,
                max_y: 0.0,
                ..CugeoGeometryCudfFlatGeobufSelection::new()
            },
        };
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
        // The projected geometry shares the attribute staging.
        let geometry_request = match (projection.geometries(), geometry_ordinals.as_slice()) {
            ([], []) => None,
            ([geometry_projection], [geometry_ordinal]) => {
                let field = &projection.fields()[*geometry_ordinal];
                validate_geometry_source(program, projection, geometry_projection, field)?;
                let native = geometry_projection.encoding()
                    == crate::planning::GeometrySourceEncoding::NativeGeometry;
                if (filegdb || kml || geopackage || osm_pbf) && !native {
                    return Err(NativeGroupedRequestError::contract(
                        "decode projected vector geometry",
                        "source geometry encoding differs from its canonical field",
                    ));
                }
                let geometry_version = context.identity()?;
                let srid = geometry_srid(geometry_projection.value_type())?;
                Some((
                    geometry_projection,
                    *geometry_ordinal,
                    geometry_version,
                    srid,
                    CugeoGeometryCudaGeometryIdentity {
                        hi: geometry_version.hi,
                        lo: geometry_version.lo,
                        assurance_hi: 0,
                        assurance_lo: 0,
                        assurance: CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,
                        srid,
                        srid_mode: cugeo_geometry_cuda::raw::SRID_UNIFORM,
                    },
                ))
            }
            _ => {
                return Err(NativeGroupedRequestError::contract(
                    "load projected vector input",
                    "a source has one geometry column, decoded once",
                ))
            }
        };
        // Without a projected geometry the decode kind is never read.
        let geometry_kind = geometry_request
            .as_ref()
            .map_or(CUGEO_GEOMETRY_CUDA_ANY, |request| match request.0.role() {
                crate::grouped_request::GroupedInputRole::Points => CUGEO_GEOMETRY_CUDA_POINT,
                crate::grouped_request::GroupedInputRole::Regions => CUGEO_GEOMETRY_CUDA_REGION,
                crate::grouped_request::GroupedInputRole::Any => CUGEO_GEOMETRY_CUDA_ANY,
            });
        let mut raw = ptr::null_mut();
        let mut geometry_raw = ptr::null_mut();
        let mut geometry_info = CugeoGeometryCudaGeometryInfo::default();
        let admit = geometry_request
            .as_ref()
            .is_some_and(|request| projection.admits_malformed_rows(request.0));
        let mut rejections = CugeoGeometryCudfDecodeRejections::new();
        let mut diagnostic = new_diagnostic();
        // SAFETY: source handles, descriptors and all output storage remain
        // live through this blocking native call.
        let status = unsafe {
            let kind = if geometry_request.is_some() {
                geometry_kind
            } else {
                0
            };
            let identity = geometry_request
                .as_ref()
                .map_or(ptr::null(), |request| &request.4);
            let decode_flags = if geometry_request
                .as_ref()
                .is_some_and(|request| request.0.has_explicit_srid())
            {
                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SOURCE_GEOMETRY_EXPLICIT_SRID
            } else {
                0
            };
            let geometry_out = if geometry_request.is_some() {
                &mut geometry_raw
            } else {
                ptr::null_mut()
            };
            let info_out = if geometry_request.is_some() {
                &mut geometry_info
            } else {
                ptr::null_mut()
            };
            if let Some(handle) = osm_pbf_source {
                (self.image.symbols.osm_pbf_source_read)(
                    handle.raw,
                    &descriptor,
                    range.as_ref().map_or(ptr::null(), |v| v),
                    kind,
                    identity,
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
                    &mut raw,
                    geometry_out,
                    info_out,
                    &mut diagnostic,
                )
            } else if let Some(handle) = kml_source {
                (self.image.symbols.kml_source_read)(
                    handle.raw,
                    &descriptor,
                    range.as_ref().map_or(ptr::null(), |v| v),
                    kind,
                    identity,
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
                    &mut raw,
                    geometry_out,
                    info_out,
                    &mut diagnostic,
                )
            } else if let Some(handle) = geopackage_source {
                (self.image.symbols.geopackage_source_read)(
                    handle.raw,
                    &descriptor,
                    range.as_ref().map_or(ptr::null(), |v| v),
                    kind,
                    identity,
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
                    &mut raw,
                    geometry_out,
                    info_out,
                    &mut diagnostic,
                )
            } else if let Some(handle) = fgdb {
                (self.image.symbols.filegdb_source_read)(
                    handle.raw,
                    &descriptor,
                    filegdb_selection
                        .as_ref()
                        .map_or(ptr::null(), |selection| selection),
                    kind,
                    identity,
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
                    &mut raw,
                    geometry_out,
                    info_out,
                    &mut diagnostic,
                )
            } else {
                (self.image.symbols.flatgeobuf_source_read)(
                    fgb.expect("FlatGeobuf source").raw,
                    &descriptor,
                    &selection,
                    kind,
                    decode_flags,
                    identity,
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
                    &mut raw,
                    geometry_out,
                    info_out,
                    &mut diagnostic,
                )
            }
        };
        // Own whatever was returned before any check can fail.
        let geometry = (!geometry_raw.is_null()).then(|| NativeGeometry {
            image: Arc::clone(&self.image),
            raw: geometry_raw,
        });
        let scanner = (!raw.is_null()).then(|| NativeScannerTable {
            image: Arc::clone(&self.image),
            raw,
        });
        // The decode names a selected row, a row of the table it read.
        let rejections = DecodedRejections::take(&self.image, operation, &rejections, &Some)?;
        if let Err(error) = check_status(operation, status, &diagnostic) {
            let Some((geometry_projection, geometry_ordinal, _, srid, _)) = &geometry_request
            else {
                return Err(error);
            };
            if let Some(refusal) =
                error.unadmitted_malformed_record(projection, geometry_projection)
            {
                return Err(refusal);
            }
            // A nonzero binding can refuse without observing geometry families;
            // only validated family feedback justifies remapping that error.
            if error.status != Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE)
                || (*srid != 0 && !error.observed_family_refusal)
            {
                return Err(error);
            }
            // As for a Shapefile: the refusal names the column's declared
            // families (the header's), since no single row is at fault.
            let declared = geometry_projection.declared_family_mask();
            let family = if declared == 0 {
                "unsupported".to_owned()
            } else {
                family_names(declared)
            };
            let mut error = error.map_detail(|detail| {
                decode_not_executable_detail(
                    detail,
                    projection.relation().as_str(),
                    &projection.fields()[*geometry_ordinal].name,
                    geometry_projection.consumer(),
                    geometry_kind,
                    &family,
                    None,
                )
            });
            error.observed_family_refusal = geometry_kind != CUGEO_GEOMETRY_CUDA_ANY;
            error.refuted = refuted_family(
                projection,
                &projection.fields()[*geometry_ordinal].name,
                geometry_kind,
                declared,
            );
            return Err(error);
        }
        let Some(scanner) = scanner else {
            return Err(null_success(operation));
        };
        if geometry_request.is_some() != geometry.is_some() {
            return Err(null_success(operation));
        }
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
                "vector scanner table has a mismatched column count or zero identity",
            ));
        }
        let views =
            self.borrow_scanner_views(context, projection, &scanner, &table_info, &ordinary)?;

        let mut decoded = Vec::with_capacity(1);
        if let (
            Some((geometry_projection, geometry_ordinal, geometry_version, srid, _)),
            Some(geometry),
        ) = (geometry_request, geometry)
        {
            let field = &projection.fields()[geometry_ordinal];
            if geometry_info.axes_mask & !CUGEO_GEOMETRY_CUDA_AXES_MASK_XY != 0 {
                return Err(NativeGroupedRequestError::not_executable(
                    "decode projected vector geometry",
                    format!(
                        "relation {} column {} has Z or M ordinates; only XY geometry executes",
                        projection.relation().as_str(),
                        field.name
                    ),
                ));
            }
            // As for WKB: MultiPoint and MultiLineString decode, but no
            // operation executes them (NotExecutable), unless the column's
            // declared families exclude them (DataContract, reported by the
            // family check below).
            let declared = geometry_projection.declared_family_mask();
            let observed = geometry_info.family_mask;
            if let Some((family, detail)) =
                decode_only_family_detail(observed, geometry_projection.consumer())
                    .filter(|_| declared == 0 || observed & !declared == 0)
            {
                return Err(NativeGroupedRequestError {
                    operation,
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
            // NULL rows add no family; a file without present rows reports
            // its header family, which its declaration holds.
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
