// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Keeps a discovered source's handle (and so its borrowed column bytes)
/// alive while its schema is registered.
pub(super) enum DiscoveredSource {
    Parquet(#[allow(dead_code)] Rc<NativeParquetSourceHandle>),
    Shapefile(#[allow(dead_code)] Rc<NativeShapefileSourceHandle>),
    FileGdb(#[allow(dead_code)] Rc<NativeFileGdbSourceHandle>),
    Kml(#[allow(dead_code)] Rc<NativeKmlSourceHandle>),
    GeoPackage(#[allow(dead_code)] Rc<NativeGeoPackageSourceHandle>),
    OsmPbf(#[allow(dead_code)] Rc<NativeOsmPbfSourceHandle>),
    FlatGeobuf(#[allow(dead_code)] Rc<NativeFlatGeobufSourceHandle>),
    GeoJson(#[allow(dead_code)] Rc<NativeGeoJsonSourceHandle>),
    Csv(#[allow(dead_code)] Rc<csv_source::NativeCsvSourceHandle>),
    Registered(#[allow(dead_code)] RegisteredTable),
}

pub(super) struct NativeShapefileSourceHandle {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfShapefileSource,
}

impl Drop for NativeShapefileSourceHandle {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired source reference.
        unsafe { (self.image.symbols.shapefile_source_release)(self.raw) };
    }
}

pub(super) struct NativeFileGdbSourceHandle {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfFilegdbSource,
}

impl Drop for NativeFileGdbSourceHandle {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired source reference.
        unsafe { (self.image.symbols.filegdb_source_release)(self.raw) };
    }
}

pub(super) struct NativeKmlSourceHandle {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfKmlSource,
}

impl Drop for NativeKmlSourceHandle {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired source reference.
        unsafe { (self.image.symbols.kml_source_release)(self.raw) };
    }
}

pub(super) struct NativeGeoPackageSourceHandle {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfGeopackageSource,
}

impl Drop for NativeGeoPackageSourceHandle {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired source reference.
        unsafe { (self.image.symbols.geopackage_source_release)(self.raw) };
    }
}

pub(super) struct NativeOsmPbfSourceHandle {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfOsmPbfSource,
}

impl Drop for NativeOsmPbfSourceHandle {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired source reference.
        unsafe { (self.image.symbols.osm_pbf_source_release)(self.raw) };
    }
}

pub(super) struct NativeFlatGeobufSourceHandle {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfFlatGeobufSource,
}

impl Drop for NativeFlatGeobufSourceHandle {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired source reference.
        unsafe { (self.image.symbols.flatgeobuf_source_release)(self.raw) };
    }
}

pub(super) struct NativeGeoJsonSourceHandle {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfGeojsonSource,
}

impl Drop for NativeGeoJsonSourceHandle {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired source reference.
        unsafe { (self.image.symbols.geojson_source_release)(self.raw) };
    }
}

impl NativeGroupedRequestRuntime {
    pub(super) fn discover_parquet_columns(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
    ) -> Result<
        (
            DiscoveredSource,
            Option<u64>,
            Vec<CugeoGeometryCudfParquetColumnInfo>,
        ),
        NativeGroupedRequestError,
    > {
        let handle = self.parquet_source(context, path, crate::source::LocalFileFormat::Parquet)?;
        let mut info = parquet_source_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source handle and initialized output are live.
        let status = unsafe {
            (self.image.symbols.parquet_source_get_info)(handle.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_parquet_source_get_info",
            status,
            &diagnostic,
        )?;
        if info.column_count > u32::MAX as u64 {
            return Err(NativeGroupedRequestError::contract(
                "discover Parquet schema",
                "source has more addressable fields than FieldId",
            ));
        }
        let mut columns = Vec::with_capacity(info.column_count as usize);
        for ordinal in 0..info.column_count {
            let mut column = parquet_column_info();
            // SAFETY: the source handle and initialized output are live.
            let status = unsafe {
                (self.image.symbols.parquet_source_get_column_info)(
                    handle.raw,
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
            columns.push(column);
        }
        Ok((
            DiscoveredSource::Parquet(handle),
            Some(info.row_count),
            columns,
        ))
    }

    pub(super) fn discover_shapefile_columns(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
    ) -> Result<
        (
            DiscoveredSource,
            Option<u64>,
            Vec<CugeoGeometryCudfParquetColumnInfo>,
        ),
        NativeGroupedRequestError,
    > {
        let handle = self.shapefile_source(context, path)?;
        let mut info = shapefile_source_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source handle and initialized output are live.
        let status = unsafe {
            (self.image.symbols.shapefile_source_get_info)(handle.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_shapefile_source_get_info",
            status,
            &diagnostic,
        )?;
        if info.column_count > u32::MAX as u64 {
            return Err(NativeGroupedRequestError::contract(
                "discover Shapefile schema",
                "source has more addressable fields than FieldId",
            ));
        }
        let mut columns = Vec::with_capacity(info.column_count as usize);
        for ordinal in 0..info.column_count {
            let mut column = parquet_column_info();
            // SAFETY: the source handle and initialized output are live.
            let status = unsafe {
                (self.image.symbols.shapefile_source_get_column_info)(
                    handle.raw,
                    ordinal,
                    &mut column,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_shapefile_source_get_column_info",
                status,
                &diagnostic,
            )?;
            columns.push(column);
        }
        Ok((DiscoveredSource::Shapefile(handle), None, columns))
    }

    /// Return the context's Shapefile source for `path`, opening it on first
    /// use (the `.shx` index and `.dbf` header are parsed once).
    pub(super) fn shapefile_source(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
    ) -> Result<Rc<NativeShapefileSourceHandle>, NativeGroupedRequestError> {
        if let Some((_, source)) = context
            .shapefile_sources
            .iter()
            .find(|(opened, _)| opened == path)
        {
            return Ok(Rc::clone(source));
        }
        let text = path.to_str().ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_shapefile_source_open",
                "local Shapefile paths must be valid UTF-8",
            )
        })?;
        let descriptor = CugeoGeometryCudfShapefileSourceDesc {
            path: bytes(text.as_bytes()),
            read_chunk_bytes: 0,
            staging: CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_AUTO,
            ..CugeoGeometryCudfShapefileSourceDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context and descriptor remain live for this synchronous
        // host-metadata open and the output pointer is initialized.
        let status = unsafe {
            (self.image.symbols.shapefile_source_open)(
                context.raw,
                &descriptor,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_shapefile_source_open",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_shapefile_source_open"));
        }
        let source = Rc::new(NativeShapefileSourceHandle {
            image: Arc::clone(&self.image),
            raw,
        });
        context
            .shapefile_sources
            .push((path.to_owned(), Rc::clone(&source)));
        Ok(source)
    }

    /// Exact logical layer fields in schema order and the known live-row count.
    /// Unsupported fields and known unsupported geometry CRS remain Opaque.
    pub(super) fn discover_filegdb_columns(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        layer: &str,
    ) -> Result<
        (
            DiscoveredSource,
            Option<u64>,
            Vec<CugeoGeometryCudfParquetColumnInfo>,
        ),
        NativeGroupedRequestError,
    > {
        let handle = self.filegdb_source(context, path, layer)?;
        let mut info = CugeoGeometryCudfFilegdbSourceInfo::new();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source handle and initialized output are live.
        let status = unsafe {
            (self.image.symbols.filegdb_source_get_info)(handle.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_filegdb_source_get_info",
            status,
            &diagnostic,
        )?;
        if info.column_count > u32::MAX as u64 {
            return Err(NativeGroupedRequestError::contract(
                "discover FileGdb schema",
                "source has more addressable fields than FieldId",
            ));
        }
        let mut columns = Vec::with_capacity(info.column_count as usize);
        for ordinal in 0..info.column_count {
            let mut column = parquet_column_info();
            // SAFETY: the source handle and initialized output are live.
            let status = unsafe {
                (self.image.symbols.filegdb_source_get_column_info)(
                    handle.raw,
                    ordinal,
                    &mut column,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_filegdb_source_get_column_info",
                status,
                &diagnostic,
            )?;
            columns.push(column);
        }
        Ok((
            DiscoveredSource::FileGdb(handle),
            Some(info.row_count),
            columns,
        ))
    }

    /// Retain the exact directory/layer binding in the request context.
    pub(super) fn filegdb_source(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        layer: &str,
    ) -> Result<Rc<NativeFileGdbSourceHandle>, NativeGroupedRequestError> {
        if let Some((_, source)) = context
            .filegdb_sources
            .iter()
            .find(|((opened, logical), _)| opened == path && logical == layer)
        {
            return Ok(Rc::clone(source));
        }
        let text = path.to_str().ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_filegdb_source_open",
                "local FileGdb paths must be valid UTF-8",
            )
        })?;
        let descriptor = CugeoGeometryCudfFilegdbSourceDesc {
            path: bytes(text.as_bytes()),
            layer: bytes(layer.as_bytes()),
            ..CugeoGeometryCudfFilegdbSourceDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context and descriptor remain live for this synchronous
        // host-metadata open and the output pointer is initialized.
        let status = unsafe {
            (self.image.symbols.filegdb_source_open)(
                context.raw,
                &descriptor,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_filegdb_source_open",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_filegdb_source_open"));
        }
        let source = Rc::new(NativeFileGdbSourceHandle {
            image: Arc::clone(&self.image),
            raw,
        });
        context
            .filegdb_sources
            .push(((path.to_owned(), layer.to_owned()), Rc::clone(&source)));
        Ok(source)
    }

    /// Exact logical layer fields in schema order and the known live-row count.
    /// Unsupported fields and known unsupported geometry CRS remain Opaque.
    pub(super) fn discover_kml_columns(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        layer: &str,
    ) -> Result<
        (
            DiscoveredSource,
            Option<u64>,
            Vec<CugeoGeometryCudfParquetColumnInfo>,
        ),
        NativeGroupedRequestError,
    > {
        let handle = self.kml_source(context, path, layer)?;
        let mut info = CugeoGeometryCudfKmlSourceInfo::new();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source handle and initialized output are live.
        let status = unsafe {
            (self.image.symbols.kml_source_get_info)(handle.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_kml_source_get_info",
            status,
            &diagnostic,
        )?;
        if info.column_count > u32::MAX as u64 {
            return Err(NativeGroupedRequestError::contract(
                "discover Kml schema",
                "source has more addressable fields than FieldId",
            ));
        }
        let mut columns = Vec::with_capacity(info.column_count as usize);
        for ordinal in 0..info.column_count {
            let mut column = parquet_column_info();
            // SAFETY: the source handle and initialized output are live.
            let status = unsafe {
                (self.image.symbols.kml_source_get_column_info)(
                    handle.raw,
                    ordinal,
                    &mut column,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_kml_source_get_column_info",
                status,
                &diagnostic,
            )?;
            columns.push(column);
        }
        Ok((DiscoveredSource::Kml(handle), Some(info.row_count), columns))
    }

    /// Retain the exact directory/layer binding in the request context.
    pub(super) fn kml_source(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        layer: &str,
    ) -> Result<Rc<NativeKmlSourceHandle>, NativeGroupedRequestError> {
        if let Some((_, source)) = context
            .kml_sources
            .iter()
            .find(|((opened, logical), _)| opened == path && logical == layer)
        {
            return Ok(Rc::clone(source));
        }
        let text = path.to_str().ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_kml_source_open",
                "local Kml paths must be valid UTF-8",
            )
        })?;
        let descriptor = CugeoGeometryCudfKmlSourceDesc {
            path: bytes(text.as_bytes()),
            layer: bytes(layer.as_bytes()),
            ..CugeoGeometryCudfKmlSourceDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context and descriptor remain live for this synchronous
        // host-metadata open and the output pointer is initialized.
        let status = unsafe {
            (self.image.symbols.kml_source_open)(
                context.raw,
                &descriptor,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status("cugeo_geometry_cudf_kml_source_open", status, &diagnostic)?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_kml_source_open"));
        }
        let source = Rc::new(NativeKmlSourceHandle {
            image: Arc::clone(&self.image),
            raw,
        });
        context
            .kml_sources
            .push(((path.to_owned(), layer.to_owned()), Rc::clone(&source)));
        Ok(source)
    }

    /// Exact logical layer fields in schema order and the known live-row count.
    /// Unsupported fields and known unsupported geometry CRS remain Opaque.
    pub(super) fn discover_geopackage_columns(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        layer: &str,
    ) -> Result<
        (
            DiscoveredSource,
            Option<u64>,
            Vec<CugeoGeometryCudfParquetColumnInfo>,
        ),
        NativeGroupedRequestError,
    > {
        let handle = self.geopackage_source(context, path, layer)?;
        let mut info = CugeoGeometryCudfGeopackageSourceInfo::new();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source handle and initialized output are live.
        let status = unsafe {
            (self.image.symbols.geopackage_source_get_info)(handle.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_geopackage_source_get_info",
            status,
            &diagnostic,
        )?;
        if info.column_count > u32::MAX as u64 {
            return Err(NativeGroupedRequestError::contract(
                "discover GeoPackage schema",
                "source has more addressable fields than FieldId",
            ));
        }
        let mut columns = Vec::with_capacity(info.column_count as usize);
        for ordinal in 0..info.column_count {
            let mut column = parquet_column_info();
            // SAFETY: the source handle and initialized output are live.
            let status = unsafe {
                (self.image.symbols.geopackage_source_get_column_info)(
                    handle.raw,
                    ordinal,
                    &mut column,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_geopackage_source_get_column_info",
                status,
                &diagnostic,
            )?;
            columns.push(column);
        }
        Ok((
            DiscoveredSource::GeoPackage(handle),
            Some(info.row_count),
            columns,
        ))
    }

    /// Retain the exact file/layer binding in the request context.
    pub(super) fn geopackage_source(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        layer: &str,
    ) -> Result<Rc<NativeGeoPackageSourceHandle>, NativeGroupedRequestError> {
        if let Some((_, source)) = context
            .geopackage_sources
            .iter()
            .find(|((opened, logical), _)| opened == path && logical == layer)
        {
            return Ok(Rc::clone(source));
        }
        let text = path.to_str().ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_geopackage_source_open",
                "local GeoPackage paths must be valid UTF-8",
            )
        })?;
        let descriptor = CugeoGeometryCudfGeopackageSourceDesc {
            path: bytes(text.as_bytes()),
            layer: bytes(layer.as_bytes()),
            ..CugeoGeometryCudfGeopackageSourceDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context and descriptor remain live for this synchronous
        // host-metadata open and the output pointer is initialized.
        let status = unsafe {
            (self.image.symbols.geopackage_source_open)(
                context.raw,
                &descriptor,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_geopackage_source_open",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_geopackage_source_open"));
        }
        let source = Rc::new(NativeGeoPackageSourceHandle {
            image: Arc::clone(&self.image),
            raw,
        });
        context
            .geopackage_sources
            .push(((path.to_owned(), layer.to_owned()), Rc::clone(&source)));
        Ok(source)
    }

    /// Exact logical layer fields in schema order and the selected row count.
    pub(super) fn discover_osm_pbf_columns(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        layer: &str,
    ) -> Result<
        (
            DiscoveredSource,
            Option<u64>,
            Vec<CugeoGeometryCudfParquetColumnInfo>,
        ),
        NativeGroupedRequestError,
    > {
        let handle = self.osm_pbf_source(context, path, layer)?;
        let mut info = CugeoGeometryCudfOsmPbfSourceInfo::new();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source handle and initialized output are live.
        let status = unsafe {
            (self.image.symbols.osm_pbf_source_get_info)(handle.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_osm_pbf_source_get_info",
            status,
            &diagnostic,
        )?;
        if info.column_count > u32::MAX as u64 {
            return Err(NativeGroupedRequestError::contract(
                "discover OSM PBF schema",
                "source has more addressable fields than FieldId",
            ));
        }
        let mut columns = Vec::with_capacity(info.column_count as usize);
        for ordinal in 0..info.column_count {
            let mut column = parquet_column_info();
            // SAFETY: the source handle and initialized output are live.
            let status = unsafe {
                (self.image.symbols.osm_pbf_source_get_column_info)(
                    handle.raw,
                    ordinal,
                    &mut column,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_osm_pbf_source_get_column_info",
                status,
                &diagnostic,
            )?;
            columns.push(column);
        }
        Ok((
            DiscoveredSource::OsmPbf(handle),
            Some(info.row_count),
            columns,
        ))
    }

    /// Retain the exact file/layer binding in the request context.
    pub(super) fn osm_pbf_source(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        layer: &str,
    ) -> Result<Rc<NativeOsmPbfSourceHandle>, NativeGroupedRequestError> {
        if let Some((_, source)) = context
            .osm_pbf_sources
            .iter()
            .find(|((opened, logical), _)| opened == path && logical == layer)
        {
            return Ok(Rc::clone(source));
        }
        let text = path.to_str().ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_osm_pbf_source_open",
                "local OSM PBF paths must be valid UTF-8",
            )
        })?;
        let descriptor = CugeoGeometryCudfOsmPbfSourceDesc {
            path: bytes(text.as_bytes()),
            layer: bytes(layer.as_bytes()),
            ..CugeoGeometryCudfOsmPbfSourceDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context and descriptor remain live for this synchronous
        // source open and the output pointer is initialized.
        let status = unsafe {
            (self.image.symbols.osm_pbf_source_open)(
                context.raw,
                &descriptor,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_osm_pbf_source_open",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_osm_pbf_source_open"));
        }
        let source = Rc::new(NativeOsmPbfSourceHandle {
            image: Arc::clone(&self.image),
            raw,
        });
        context
            .osm_pbf_sources
            .push(((path.to_owned(), layer.to_owned()), Rc::clone(&source)));
        Ok(source)
    }

    /// Header columns plus the trailing Binary `geometry` column; the row
    /// count is the header features_count, unknown when it is 0.
    pub(super) fn discover_flatgeobuf_columns(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
    ) -> Result<
        (
            DiscoveredSource,
            Option<u64>,
            Vec<CugeoGeometryCudfParquetColumnInfo>,
        ),
        NativeGroupedRequestError,
    > {
        let handle = self.flatgeobuf_source(context, path)?;
        let mut info = flatgeobuf_source_info();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source handle and initialized output are live.
        let status = unsafe {
            (self.image.symbols.flatgeobuf_source_get_info)(handle.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_flatgeobuf_source_get_info",
            status,
            &diagnostic,
        )?;
        if info.column_count > u32::MAX as u64 {
            return Err(NativeGroupedRequestError::contract(
                "discover FlatGeobuf schema",
                "source has more addressable fields than FieldId",
            ));
        }
        let mut columns = Vec::with_capacity(info.column_count as usize);
        for ordinal in 0..info.column_count {
            let mut column = parquet_column_info();
            // SAFETY: the source handle and initialized output are live.
            let status = unsafe {
                (self.image.symbols.flatgeobuf_source_get_column_info)(
                    handle.raw,
                    ordinal,
                    &mut column,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_flatgeobuf_source_get_column_info",
                status,
                &diagnostic,
            )?;
            columns.push(column);
        }
        // A header count of 0 means unknown in FlatGeobuf.
        Ok((
            DiscoveredSource::FlatGeobuf(handle),
            (info.features_count != 0).then_some(info.features_count),
            columns,
        ))
    }

    /// Return the context's FlatGeobuf source for `path`, opening it on first
    /// use (its header is verified and parsed once).
    pub(super) fn flatgeobuf_source(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
    ) -> Result<Rc<NativeFlatGeobufSourceHandle>, NativeGroupedRequestError> {
        if let Some((_, source)) = context
            .flatgeobuf_sources
            .iter()
            .find(|(opened, _)| opened == path)
        {
            return Ok(Rc::clone(source));
        }
        let text = path.to_str().ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_flatgeobuf_source_open",
                "local FlatGeobuf paths must be valid UTF-8",
            )
        })?;
        let descriptor = CugeoGeometryCudfFlatGeobufSourceDesc {
            path: bytes(text.as_bytes()),
            ..CugeoGeometryCudfFlatGeobufSourceDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context and descriptor remain live for this synchronous
        // host-metadata open and the output pointer is initialized.
        let status = unsafe {
            (self.image.symbols.flatgeobuf_source_open)(
                context.raw,
                &descriptor,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_flatgeobuf_source_open",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_flatgeobuf_source_open"));
        }
        let source = Rc::new(NativeFlatGeobufSourceHandle {
            image: Arc::clone(&self.image),
            raw,
        });
        context
            .flatgeobuf_sources
            .push((path.to_owned(), Rc::clone(&source)));
        Ok(source)
    }

    /// The Feature id column (when any Feature has one), the property
    /// columns and the trailing Binary `geometry` column, by the reader's
    /// typing; the row count is the Feature count.
    pub(super) fn discover_geojson_columns(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        format: crate::source::LocalFileFormat,
    ) -> Result<
        (
            DiscoveredSource,
            Option<u64>,
            Vec<CugeoGeometryCudfParquetColumnInfo>,
        ),
        NativeGroupedRequestError,
    > {
        let handle = self.geojson_source(context, path, format)?;
        let mut info = CugeoGeometryCudfGeojsonSourceInfo::new();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the source handle and initialized output are live.
        let status = unsafe {
            (self.image.symbols.geojson_source_get_info)(handle.raw, &mut info, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_geojson_source_get_info",
            status,
            &diagnostic,
        )?;
        if Some(info.format) != geojson_document_format(format) {
            return Err(NativeGroupedRequestError::contract(
                "discover GeoJSON schema",
                "source reports another document format than the one opened",
            ));
        }
        if info.column_count > u32::MAX as u64 {
            return Err(NativeGroupedRequestError::contract(
                "discover GeoJSON schema",
                "source has more addressable fields than FieldId",
            ));
        }
        let mut columns = Vec::with_capacity(info.column_count as usize);
        for ordinal in 0..info.column_count {
            let mut column = parquet_column_info();
            // SAFETY: the source handle and initialized output are live.
            let status = unsafe {
                (self.image.symbols.geojson_source_get_column_info)(
                    handle.raw,
                    ordinal,
                    &mut column,
                    &mut diagnostic,
                )
            };
            check_status(
                "cugeo_geometry_cudf_geojson_source_get_column_info",
                status,
                &diagnostic,
            )?;
            columns.push(column);
        }
        if columns
            .last()
            .is_none_or(|geometry| geometry.is_geometry == 0)
        {
            return Err(NativeGroupedRequestError::contract(
                "discover GeoJSON schema",
                "source reports no trailing geometry column",
            ));
        }
        Ok((
            DiscoveredSource::GeoJson(handle),
            Some(info.feature_count),
            columns,
        ))
    }

    /// Return the context's GeoJSON source for `path` read as `format`,
    /// opening it on first use (the document is read, framed and its
    /// properties typed once, and stays resident).
    pub(super) fn geojson_source(
        &self,
        context: &mut NativeGroupedContext,
        path: &Path,
        format: crate::source::LocalFileFormat,
    ) -> Result<Rc<NativeGeoJsonSourceHandle>, NativeGroupedRequestError> {
        let Some(document) = geojson_document_format(format) else {
            return Err(unrouted_source(path, format));
        };
        if let Some((_, _, source)) = context
            .geojson_sources
            .iter()
            .find(|(opened, opened_format, _)| opened == path && *opened_format == format)
        {
            return Ok(Rc::clone(source));
        }
        let text = path.to_str().ok_or_else(|| {
            NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_geojson_source_open",
                "local GeoJSON paths must be valid UTF-8",
            )
        })?;
        let descriptor = CugeoGeometryCudfGeojsonSourceDesc {
            path: bytes(text.as_bytes()),
            format: document,
            staging: CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_AUTO,
            ..CugeoGeometryCudfGeojsonSourceDesc::new()
        };
        let mut raw = ptr::null_mut();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context and descriptor remain live for this blocking
        // open and the output pointer is initialized.
        let status = unsafe {
            (self.image.symbols.geojson_source_open)(
                context.raw,
                &descriptor,
                &mut raw,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_geojson_source_open",
            status,
            &diagnostic,
        )?;
        if raw.is_null() {
            return Err(null_success("cugeo_geometry_cudf_geojson_source_open"));
        }
        let source = Rc::new(NativeGeoJsonSourceHandle {
            image: Arc::clone(&self.image),
            raw,
        });
        context
            .geojson_sources
            .push((path.to_owned(), format, Rc::clone(&source)));
        Ok(source)
    }
}

/// The `cugeo_geometry_cudf_geojson_format` a GeoJSON catalog format opens as.
fn geojson_document_format(format: crate::source::LocalFileFormat) -> Option<u32> {
    match format {
        crate::source::LocalFileFormat::GeoJson => {
            Some(CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION)
        }
        crate::source::LocalFileFormat::GeoJsonSeq => Some(CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE),
        _ => None,
    }
}
