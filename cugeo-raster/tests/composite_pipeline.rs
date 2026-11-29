// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod common;

use common::temp_file::TempFile;
use common::tiff_builder::classic_u8_strip_compressed;
#[cfg(feature = "orthorect")]
use common::tiff_builder::geotiff_strip;
use cugeo_raster::composite_pipeline::{
    CompositePipelineBuilder, CompositePipelineOptions, PipelineCancellationToken,
    PipelineExecutionState, PipelineHostOutcome,
};
use cugeo_raster::{
    AffinePlan, BestPixelSpec, CandidateRasterSchema, CompositeOutputMut, CompositePlan,
    CompositePolicy, DataType, FootprintPrecision, GapFillSpec, GridSchema, Interpolation,
    OutputProducts, PixelBounds, RasterSchema, RasterSource, Reducer, ReducerStatus,
    SceneCandidateSources, SceneGeometry, SceneId, SceneImagerySource, SceneOrdinal,
    SceneRasterFieldSource, SceneRegistration, SceneSource, SceneTimestamp, SceneValidityRule,
    SceneValiditySource, TiePolicy, TileShape, WarpOptions,
};
use std::sync::Arc;

use cugeo_raster::{GeoGrid, ReprojectPlan};

struct TiffFixture {
    _file: TempFile,
    source: Arc<RasterSource>,
}

impl TiffFixture {
    fn u8(label: &str, pixels: &[u8], width: usize, height: usize) -> Self {
        Self::u8_with_compression(label, pixels, width, height, 1)
    }

    fn u8_with_compression(
        label: &str,
        pixels: &[u8],
        width: usize,
        height: usize,
        compression: u16,
    ) -> Self {
        assert_eq!(pixels.len(), width * height);
        Self::raw(
            label,
            &classic_u8_strip_compressed(pixels, width as u32, height as u32, compression),
        )
    }

    fn raw(label: &str, bytes: &[u8]) -> Self {
        let file = TempFile::write(&format!("composite-pipeline-{label}"), bytes);
        let source = Arc::new(RasterSource::open(file.path()).unwrap());
        Self {
            _file: file,
            source,
        }
    }
}

#[cfg(feature = "orthorect")]
fn orthorect_plan(width: usize, height: usize) -> Arc<cugeo_raster::OrthorectifyPlan> {
    orthorect_plan_with_bands(width, height, 1)
}

#[cfg(feature = "orthorect")]
fn orthorect_plan_with_bands(
    width: usize,
    height: usize,
    bands: usize,
) -> Arc<cugeo_raster::OrthorectifyPlan> {
    orthorect_plan_with_terrain_crs(width, height, bands, "EPSG:4326")
}

#[cfg(feature = "orthorect")]
fn orthorect_plan_with_terrain_crs(
    width: usize,
    height: usize,
    bands: usize,
    terrain_crs: &str,
) -> Arc<cugeo_raster::OrthorectifyPlan> {
    use cugeo_raster::{
        OrthorectifyGrid, OrthorectifyOptions, RpcModel, SensorModelHandle, TerrainDataType,
        TerrainGrid, TerrainOptions, TerrainPlan, TerrainUnit, TerrainVerticalReference,
        GEOTIFF_RPC_VALUE_COUNT,
    };

    let grid = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let terrain = TerrainPlan::raster(
        TerrainGrid::new(width, height, grid, terrain_crs).unwrap(),
        TerrainOptions {
            interpolation: Interpolation::Nearest,
            dtype: TerrainDataType::F32,
            scale: 1.0,
            offset: 0.0,
            nodata: None,
            units: TerrainUnit::Metre,
            vertical_reference: TerrainVerticalReference::Wgs84Ellipsoid,
        },
    )
    .unwrap();
    let mut rpc_values = [0.0; GEOTIFF_RPC_VALUE_COUNT];
    rpc_values[2] = -0.5;
    rpc_values[3] = -0.5;
    rpc_values[7] = 1.0;
    rpc_values[8] = 1.0;
    rpc_values[9] = 1.0;
    rpc_values[10] = 1.0;
    rpc_values[11] = 1.0;
    rpc_values[14] = 1.0;
    rpc_values[32] = 1.0;
    rpc_values[53] = 1.0;
    rpc_values[72] = 1.0;
    let sensor = SensorModelHandle::rpc(RpcModel::from_geotiff_tag(&rpc_values).unwrap());
    let options = OrthorectifyOptions::new(
        width,
        height,
        bands,
        DataType::U8,
        OrthorectifyGrid::new(width, height, grid, "EPSG:4326").unwrap(),
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 255.0,
        },
    )
    .unwrap();
    Arc::new(
        cugeo_raster::OrthorectifyPlan::new(Arc::new(sensor), Arc::new(terrain), options).unwrap(),
    )
}

fn plan(width: usize, height: usize, reducer: Reducer) -> CompositePlan {
    CompositePlan::new(
        GridSchema::new(
            width,
            height,
            1,
            DataType::U8,
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            None,
        )
        .unwrap(),
        RasterSchema::new(1, DataType::U8).unwrap(),
        reducer,
        CompositePolicy::default(),
        OutputProducts::default(),
    )
    .unwrap()
}

fn plan_with_bands(width: usize, height: usize, bands: usize, reducer: Reducer) -> CompositePlan {
    CompositePlan::new(
        GridSchema::new(
            width,
            height,
            bands,
            DataType::U8,
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            None,
        )
        .unwrap(),
        RasterSchema::new(bands, DataType::U8).unwrap(),
        reducer,
        CompositePolicy::default(),
        OutputProducts::default(),
    )
    .unwrap()
}

fn options(width: usize, height: usize) -> CompositePipelineOptions {
    CompositePipelineOptions::new(
        2 * 1024 * 1024,
        TileShape::new(width, height).unwrap(),
        TileShape::new(1, 1).unwrap(),
    )
    .unwrap()
    .with_allocator_slack_bytes(0)
}

fn scene(
    fixture: &TiffFixture,
    id: u64,
    ordinal: u64,
    geometry: SceneGeometry,
    footprint: PixelBounds,
) -> SceneRegistration {
    SceneRegistration {
        id: SceneId::new(id),
        ordinal: SceneOrdinal::new(ordinal),
        acquisition_time: Some(SceneTimestamp::from_unix_nanoseconds(ordinal as i64)),
        source: SceneSource::native_tiff(Arc::clone(&fixture.source), 0).unwrap(),
        geometry,
        footprint,
        footprint_precision: FootprintPrecision::ExactRectangle,
    }
}

fn field(fixture: &TiffFixture) -> SceneRasterFieldSource {
    SceneRasterFieldSource::native_tiff(Arc::clone(&fixture.source), 0).unwrap()
}

fn mapped_field(fixture: &TiffFixture, interpolation: Interpolation) -> SceneRasterFieldSource {
    SceneRasterFieldSource::native_tiff_mapped(Arc::clone(&fixture.source), 0, interpolation)
        .unwrap()
}

fn scene_with_candidates(
    fixture: &TiffFixture,
    id: u64,
    ordinal: u64,
    footprint: PixelBounds,
    candidates: SceneCandidateSources,
) -> SceneRegistration {
    let mut registration = scene(
        fixture,
        id,
        ordinal,
        SceneGeometry::already_aligned(),
        footprint,
    );
    registration.source = registration.source.with_candidate_sources(candidates);
    registration
}

fn run_tile(
    pipeline: &cugeo_raster::composite_pipeline::CompositePipeline,
    tile_index: usize,
) -> (Vec<f64>, Vec<ReducerStatus>, Vec<u64>, PipelineHostOutcome) {
    let tile = pipeline.schedule().tiles[tile_index].region;
    let pixels = tile.width * tile.height;
    let mut values = vec![-1.0; pixels];
    let mut validity = vec![0; pixels.div_ceil(8)];
    let mut status = vec![ReducerStatus::NumericalFailure; pixels];
    let mut count = vec![u64::MAX; pixels];
    let outcome = {
        let mut output =
            CompositeOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
        pipeline
            .execute_host_tile_at(tile_index, &mut output, None)
            .unwrap()
    };
    (values, status, count, outcome)
}

#[test]
fn sealed_order_overlap_and_exact_aligned_rois_drive_each_output_tile() {
    let low = TiffFixture::u8("aligned-low", &[5; 12], 4, 3);
    let high = TiffFixture::u8("aligned-high", &[9; 12], 4, 3);
    let mut builder = CompositePipelineBuilder::new(
        plan(4, 3, Reducer::last_valid(1, DataType::U8, 255.0).unwrap()),
        options(2, 3),
    )
    .unwrap();
    let left = PixelBounds::new(0, 0, 2, 3).unwrap();
    builder
        .add_scene(scene(&high, 90, 20, SceneGeometry::already_aligned(), left))
        .unwrap();
    builder
        .add_scene(scene(&low, 50, 10, SceneGeometry::already_aligned(), left))
        .unwrap();
    let pipeline = builder.seal().unwrap();

    assert_eq!(pipeline.registry().scenes()[0].id(), SceneId::new(50));
    assert_eq!(pipeline.registry().scenes()[1].id(), SceneId::new(90));
    assert!(!pipeline.capabilities().aligned_device_file_executor);
    assert!(pipeline
        .capabilities()
        .aligned_device_file_executor_reason
        .contains("scratch"));
    assert!(pipeline
        .explain_json()
        .contains("\"aligned_device_file_executor\":false"));
    assert_eq!(pipeline.schedule().tiles.len(), 2);
    let (values, status, count, outcome) = run_tile(&pipeline, 0);
    assert_eq!(values, vec![9.0; 6]);
    assert_eq!(status, vec![ReducerStatus::Valid; 6]);
    assert_eq!(count, vec![2; 6]);
    let receipt = outcome.receipt();
    assert!(outcome.is_completed());
    assert_eq!(receipt.overlapping_scene_count, 2);
    assert_eq!(receipt.geometry.already_aligned_candidates, 2);
    assert_eq!(receipt.source_windows.planned, 2);
    assert_eq!(receipt.source_windows.maximum_pixels, 6);
    assert_eq!(receipt.source_windows.decoded_bytes, 12);
    assert_eq!(receipt.backpressure.maximum_in_flight_candidates, 1);
    assert!(!receipt.spill_used);
    assert!(!receipt.fallback_used);
    assert!(!receipt.gpu_used);
    assert!(!receipt.gds_used);

    let (values, status, count, outcome) = run_tile(&pipeline, 1);
    assert_eq!(values, vec![255.0; 6]);
    assert_eq!(status, vec![ReducerStatus::NoObservations; 6]);
    assert_eq!(count, vec![0; 6]);
    assert_eq!(outcome.receipt().overlapping_scene_count, 0);
}

#[test]
fn affine_path_reads_the_planned_roi_and_reuses_one_candidate_buffer() {
    let fixture = TiffFixture::u8("affine", &(1u8..=12).collect::<Vec<_>>(), 4, 3);
    let affine = Arc::new(
        AffinePlan::new(
            4,
            3,
            4,
            3,
            1,
            DataType::U8,
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            WarpOptions {
                nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Nearest,
                source_nodata: None,
                output_fill: 255.0,
            },
        )
        .unwrap(),
    );
    let mut builder = CompositePipelineBuilder::new(
        plan(4, 3, Reducer::first_valid(1, DataType::U8, 255.0).unwrap()),
        options(2, 3),
    )
    .unwrap();
    builder
        .add_scene(scene(
            &fixture,
            1,
            1,
            SceneGeometry::affine(affine),
            PixelBounds::new(0, 0, 4, 3).unwrap(),
        ))
        .unwrap();
    let pipeline = builder.seal().unwrap();
    let (values, _, _, outcome) = run_tile(&pipeline, 0);
    assert_eq!(values, vec![1.0, 2.0, 5.0, 6.0, 9.0, 10.0]);
    let receipt = outcome.receipt();
    assert_eq!(receipt.geometry.affine_host_candidates, 1);
    assert_eq!(receipt.source_windows.maximum_pixels, 6);
    assert_eq!(receipt.source_windows.decoded_bytes, 6);
    assert_eq!(receipt.stages.geometry.calls, 1);
}

#[test]
fn reprojection_prepares_and_reads_an_exact_tile_roi() {
    let fixture = TiffFixture::u8("reproject-roi", &(1u8..=16).collect::<Vec<_>>(), 8, 2);
    let reproject = Arc::new(
        ReprojectPlan::new(
            GeoGrid::new(8, 2, [0.0, 111_319.490_793, 0.0, 0.0, 0.0, 111_319.490_793]).unwrap(),
            "EPSG:3857",
            GeoGrid::new(2, 2, [3.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap(),
            "EPSG:4326",
            1,
            DataType::U8,
            WarpOptions {
                nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Nearest,
                source_nodata: None,
                output_fill: 255.0,
            },
            None,
        )
        .unwrap(),
    );
    let mut builder = CompositePipelineBuilder::new(
        plan(2, 2, Reducer::first_valid(1, DataType::U8, 255.0).unwrap()),
        options(2, 2),
    )
    .unwrap();
    builder
        .add_scene(scene(
            &fixture,
            1,
            1,
            SceneGeometry::reproject(reproject),
            PixelBounds::new(0, 0, 2, 2).unwrap(),
        ))
        .unwrap();
    let pipeline = builder.seal().unwrap();
    let (values, status, _, outcome) = run_tile(&pipeline, 0);
    assert_eq!(values, vec![4.0, 5.0, 12.0, 13.0]);
    assert_eq!(status, vec![ReducerStatus::Valid; 4]);
    let receipt = outcome.receipt();
    assert_eq!(receipt.source_windows.maximum_pixels, 4);
    assert_eq!(receipt.source_windows.decoded_bytes, 4);
    assert_eq!(receipt.candidate_fields.imagery_reads, 1);
    assert!(receipt.memory.reusable_reprojection_geometry_bytes > 0);
}

#[test]
fn reprojection_maps_explicit_validity_with_the_imagery_coordinate_view() {
    let fixture = TiffFixture::u8(
        "reproject-validity-image",
        &(1u8..=16).collect::<Vec<_>>(),
        8,
        2,
    );
    let validity = TiffFixture::u8(
        "reproject-validity-mask",
        &[1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1],
        8,
        2,
    );
    let reproject = Arc::new(
        ReprojectPlan::new(
            GeoGrid::new(8, 2, [0.0, 111_319.490_793, 0.0, 0.0, 0.0, 111_319.490_793]).unwrap(),
            "EPSG:3857",
            GeoGrid::new(2, 2, [3.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap(),
            "EPSG:4326",
            1,
            DataType::U8,
            WarpOptions {
                nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Nearest,
                source_nodata: None,
                output_fill: 255.0,
            },
            None,
        )
        .unwrap(),
    );
    let schema = CandidateRasterSchema {
        imagery_dtype: DataType::U8,
        imagery_bands: 1,
        has_validity: true,
        has_status: true,
        qa_dtype: None,
        quality_dtype: None,
        index_dtype: None,
    };
    let mut builder = CompositePipelineBuilder::new_with_schema(
        plan(2, 2, Reducer::first_valid(1, DataType::U8, 255.0).unwrap()),
        schema,
        options(2, 2),
    )
    .unwrap();
    let source = SceneSource::native_tiff(Arc::clone(&fixture.source), 0)
        .unwrap()
        .with_candidate_sources(SceneCandidateSources {
            validity: Some(
                SceneValiditySource::new(
                    mapped_field(&validity, Interpolation::Nearest),
                    SceneValidityRule::NonZeroIsValid,
                )
                .unwrap(),
            ),
            ..SceneCandidateSources::default()
        });
    builder
        .add_scene(SceneRegistration {
            id: SceneId::new(1),
            ordinal: SceneOrdinal::new(1),
            acquisition_time: Some(SceneTimestamp::from_unix_nanoseconds(1)),
            source,
            geometry: SceneGeometry::reproject(reproject),
            footprint: PixelBounds::new(0, 0, 2, 2).unwrap(),
            footprint_precision: FootprintPrecision::ExactRectangle,
        })
        .unwrap();
    let pipeline = builder.seal().unwrap();
    let (values, status, count, outcome) = run_tile(&pipeline, 0);
    assert_eq!(values, vec![4.0, 255.0, 255.0, 13.0]);
    assert_eq!(
        status,
        vec![
            ReducerStatus::Valid,
            ReducerStatus::NoObservations,
            ReducerStatus::NoObservations,
            ReducerStatus::Valid,
        ]
    );
    assert_eq!(count, vec![1, 0, 0, 1]);
    let receipt = outcome.receipt();
    assert_eq!(receipt.candidate_fields.validity_reads, 1);
    assert_eq!(receipt.candidate_fields.mapped_nearest_reads, 1);
    assert_eq!(receipt.source_windows.maximum_pixels, 4);
    assert_eq!(receipt.source_windows.decoded_bytes, 8);
}

#[test]
fn multipass_reducer_replays_the_same_sealed_file_order() {
    let fixtures = [
        TiffFixture::u8("medoid-a", &[1; 4], 2, 2),
        TiffFixture::u8("medoid-b", &[5; 4], 2, 2),
        TiffFixture::u8("medoid-c", &[9; 4], 2, 2),
    ];
    let mut builder = CompositePipelineBuilder::new(
        plan(
            2,
            2,
            Reducer::medoid(1, DataType::U8, 255.0, TiePolicy::default()).unwrap(),
        ),
        options(2, 2),
    )
    .unwrap();
    for (index, fixture) in fixtures.iter().enumerate().rev() {
        builder
            .add_scene(scene(
                fixture,
                100 + index as u64,
                index as u64 + 1,
                SceneGeometry::already_aligned(),
                PixelBounds::new(0, 0, 2, 2).unwrap(),
            ))
            .unwrap();
    }
    let pipeline = builder.seal().unwrap();
    let (values, _, count, outcome) = run_tile(&pipeline, 0);
    assert_eq!(values, vec![5.0; 4]);
    assert_eq!(count, vec![3; 4]);
    let receipt = outcome.receipt();
    assert_eq!(receipt.required_passes, 2);
    assert_eq!(receipt.stages.storage_read.calls, 6);
    assert_eq!(receipt.stages.replay_transition.calls, 1);
    assert_eq!(receipt.backpressure.submission_boundaries, 6);
    assert_eq!(receipt.backpressure.recycled_candidate_buffers, 5);
}

#[test]
fn cancellation_is_observed_before_file_reads_and_does_not_publish_output() {
    let fixture = TiffFixture::u8("cancel", &[7; 4], 2, 2);
    let mut builder = CompositePipelineBuilder::new(
        plan(2, 2, Reducer::first_valid(1, DataType::U8, 255.0).unwrap()),
        options(2, 2),
    )
    .unwrap();
    builder
        .add_scene(scene(
            &fixture,
            1,
            1,
            SceneGeometry::already_aligned(),
            PixelBounds::new(0, 0, 2, 2).unwrap(),
        ))
        .unwrap();
    let pipeline = builder.seal().unwrap();
    let cancellation = PipelineCancellationToken::new();
    cancellation.cancel();
    let mut values = vec![123.0; 4];
    let mut validity = vec![0x5a];
    let mut status = vec![ReducerStatus::Valid; 4];
    let mut count = vec![77; 4];
    let outcome = {
        let mut output =
            CompositeOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
        pipeline
            .execute_host_tile_at(0, &mut output, Some(&cancellation))
            .unwrap()
    };
    assert!(matches!(outcome, PipelineHostOutcome::Cancelled(_)));
    assert_eq!(outcome.receipt().state, PipelineExecutionState::Cancelled);
    assert_eq!(outcome.receipt().stages.storage_read.calls, 0);
    assert_eq!(values, vec![123.0; 4]);
    assert_eq!(validity, vec![0x5a]);
    assert_eq!(status, vec![ReducerStatus::Valid; 4]);
    assert_eq!(count, vec![77; 4]);
}

#[test]
fn ordered_imagery_and_affine_validity_reuse_exact_partial_tile_views() {
    let red = TiffFixture::u8("ordered-red", &[1, 2, 3, 4, 5, 6, 7, 8], 4, 2);
    let nir = TiffFixture::u8("ordered-nir", &[11, 12, 13, 14, 15, 16, 17, 18], 4, 2);
    let qa = TiffFixture::u8("ordered-qa", &[0; 8], 4, 2);
    let affine = Arc::new(
        AffinePlan::new(
            4,
            2,
            3,
            2,
            2,
            DataType::U8,
            [1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            WarpOptions {
                nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Nearest,
                source_nodata: None,
                output_fill: 255.0,
            },
        )
        .unwrap(),
    );
    let schema = CandidateRasterSchema {
        imagery_dtype: DataType::U8,
        imagery_bands: 2,
        has_validity: true,
        has_status: true,
        qa_dtype: None,
        quality_dtype: None,
        index_dtype: None,
    };
    let mut builder = CompositePipelineBuilder::new_with_schema(
        plan_with_bands(
            3,
            2,
            2,
            Reducer::first_valid(2, DataType::U8, 255.0).unwrap(),
        ),
        schema,
        CompositePipelineOptions::new(
            2 * 1024 * 1024,
            TileShape::new(2, 2).unwrap(),
            TileShape::new(1, 1).unwrap(),
        )
        .unwrap()
        .with_allocator_slack_bytes(0),
    )
    .unwrap();
    let imagery = SceneImagerySource::ordered_fields(vec![field(&red), field(&nir)]).unwrap();
    let source =
        SceneSource::native_tiff_fields(imagery).with_candidate_sources(SceneCandidateSources {
            validity: Some(
                SceneValiditySource::new(
                    mapped_field(&qa, Interpolation::Nearest),
                    SceneValidityRule::ZeroIsValid,
                )
                .unwrap(),
            ),
            ..SceneCandidateSources::default()
        });
    builder
        .add_scene(SceneRegistration {
            id: SceneId::new(1),
            ordinal: SceneOrdinal::new(1),
            acquisition_time: Some(SceneTimestamp::from_unix_nanoseconds(1)),
            source,
            geometry: SceneGeometry::affine(affine),
            footprint: PixelBounds::new(0, 0, 3, 2).unwrap(),
            footprint_precision: FootprintPrecision::ExactRectangle,
        })
        .unwrap();
    let pipeline = builder.seal().unwrap();
    assert_eq!(pipeline.schedule().tiles.len(), 2);
    let mut arena = pipeline.create_host_buffers().unwrap();

    let execute =
        |tile_index: usize,
         arena: &mut cugeo_raster::composite_pipeline::CompositePipelineHostBuffers| {
            let tile = pipeline.schedule().tiles[tile_index].region;
            let pixels = tile.width * tile.height;
            let mut values = vec![-1.0; pixels * 2];
            let mut validity = vec![0; pixels.div_ceil(8)];
            let mut status = vec![ReducerStatus::NumericalFailure; pixels];
            let mut count = vec![u64::MAX; pixels];
            let outcome = {
                let mut output =
                    CompositeOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
                pipeline
                    .execute_host_tile_at_with_buffers(tile_index, &mut output, arena, None)
                    .unwrap()
            };
            (values, outcome)
        };
    let (left, first) = execute(0, &mut arena);
    assert_eq!(left, vec![2.0, 12.0, 3.0, 13.0, 6.0, 16.0, 7.0, 17.0]);
    assert!(!first.receipt().memory.arena_reused);
    let (right, second) = execute(1, &mut arena);
    assert_eq!(right, vec![4.0, 14.0, 8.0, 18.0]);
    assert!(second.receipt().memory.arena_reused);
    assert_eq!(second.receipt().memory.arena_prior_executions, 1);
    assert_eq!(second.receipt().candidate_fields.imagery_reads, 2);
    assert_eq!(second.receipt().candidate_fields.validity_reads, 1);
    assert_eq!(second.receipt().candidate_fields.mapped_nearest_reads, 1);
    assert_eq!(arena.execution_count(), 2);
}

#[test]
fn registration_rejects_missing_typed_qa_and_unsupported_tiff_layouts() {
    let reducer = Reducer::first_valid(1, DataType::U8, 255.0).unwrap();
    let plain = TiffFixture::u8("missing-qa", &[1], 1, 1);
    let qa_schema = CandidateRasterSchema {
        imagery_dtype: DataType::U8,
        imagery_bands: 1,
        has_validity: false,
        has_status: true,
        qa_dtype: Some(DataType::U8),
        quality_dtype: None,
        index_dtype: None,
    };
    let mut qa_builder = CompositePipelineBuilder::new_with_schema(
        plan(1, 1, reducer.clone()),
        qa_schema,
        options(1, 1),
    )
    .unwrap();
    let error = qa_builder
        .add_scene(scene(
            &plain,
            7,
            7,
            SceneGeometry::already_aligned(),
            PixelBounds::new(0, 0, 1, 1).unwrap(),
        ))
        .unwrap_err();
    assert!(error.to_string().contains("QA source dtype/presence"));

    let compressed = TiffFixture::u8_with_compression("compressed", &[1], 1, 1, 5);
    let mut builder = CompositePipelineBuilder::new(plan(1, 1, reducer), options(1, 1)).unwrap();
    let error = builder
        .add_scene(scene(
            &compressed,
            1,
            1,
            SceneGeometry::already_aligned(),
            PixelBounds::new(0, 0, 1, 1).unwrap(),
        ))
        .unwrap_err();
    assert!(error.to_string().contains("requires uncompressed TIFF"));
}

#[test]
fn mapped_scalar_registration_requires_explicit_field_semantics() {
    let image = TiffFixture::u8("mapped-policy-image", &[7], 1, 1);
    let validity = TiffFixture::u8("mapped-policy-validity", &[1], 1, 1);
    let schema = CandidateRasterSchema {
        imagery_dtype: DataType::U8,
        imagery_bands: 1,
        has_validity: true,
        has_status: true,
        qa_dtype: None,
        quality_dtype: None,
        index_dtype: None,
    };
    let affine = || {
        Arc::new(
            AffinePlan::new(
                1,
                1,
                1,
                1,
                1,
                DataType::U8,
                [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                WarpOptions {
                    nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                    invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                    interpolation: Interpolation::Nearest,
                    source_nodata: None,
                    output_fill: 255.0,
                },
            )
            .unwrap(),
        )
    };
    let registration = |validity_field| {
        let mut scene = scene(
            &image,
            1,
            1,
            SceneGeometry::affine(affine()),
            PixelBounds::new(0, 0, 1, 1).unwrap(),
        );
        scene.source = scene.source.with_candidate_sources(SceneCandidateSources {
            validity: Some(
                SceneValiditySource::new(validity_field, SceneValidityRule::NonZeroIsValid)
                    .unwrap(),
            ),
            ..SceneCandidateSources::default()
        });
        scene
    };
    let builder = || {
        CompositePipelineBuilder::new_with_schema(
            plan(1, 1, Reducer::first_valid(1, DataType::U8, 255.0).unwrap()),
            schema,
            options(1, 1),
        )
        .unwrap()
    };

    let mut missing = builder();
    let error = missing
        .add_scene(registration(field(&validity)))
        .unwrap_err();
    assert!(error.to_string().contains("explicit interpolation policy"));

    let mut bilinear = builder();
    let error = bilinear
        .add_scene(registration(mapped_field(
            &validity,
            Interpolation::Bilinear,
        )))
        .unwrap_err();
    assert!(error.to_string().contains("require nearest interpolation"));
}

#[test]
fn best_pixel_reads_explicit_qa_quality_and_metric_sources() {
    let imagery_a = TiffFixture::u8("best-image-a", &[10, 10], 2, 1);
    let imagery_b = TiffFixture::u8("best-image-b", &[20, 20], 2, 1);
    let qa_a = TiffFixture::u8("best-qa-a", &[0, 2], 2, 1);
    let qa_b = TiffFixture::u8("best-qa-b", &[1, 1], 2, 1);
    let quality_a = TiffFixture::u8("best-quality-a", &[5, 5], 2, 1);
    let quality_b = TiffFixture::u8("best-quality-b", &[9, 9], 2, 1);
    let metric_a = TiffFixture::u8("best-metric-a", &[10, 10], 2, 1);
    let metric_b = TiffFixture::u8("best-metric-b", &[1, 1], 2, 1);
    let schema = CandidateRasterSchema {
        imagery_dtype: DataType::U8,
        imagery_bands: 1,
        has_validity: false,
        has_status: true,
        qa_dtype: Some(DataType::U8),
        quality_dtype: Some(DataType::U8),
        index_dtype: Some(DataType::U8),
    };
    let mut builder = CompositePipelineBuilder::new_with_schema(
        plan(
            2,
            1,
            Reducer::best_pixel(1, DataType::U8, 255.0, BestPixelSpec::default()).unwrap(),
        ),
        schema,
        options(2, 1),
    )
    .unwrap();
    let footprint = PixelBounds::new(0, 0, 2, 1).unwrap();
    builder
        .add_scene(scene_with_candidates(
            &imagery_a,
            1,
            1,
            footprint,
            SceneCandidateSources {
                qa: Some(field(&qa_a)),
                quality: Some(field(&quality_a)),
                index: Some(field(&metric_a)),
                ..SceneCandidateSources::default()
            },
        ))
        .unwrap();
    builder
        .add_scene(scene_with_candidates(
            &imagery_b,
            2,
            2,
            footprint,
            SceneCandidateSources {
                qa: Some(field(&qa_b)),
                quality: Some(field(&quality_b)),
                index: Some(field(&metric_b)),
                ..SceneCandidateSources::default()
            },
        ))
        .unwrap();
    let pipeline = builder.seal().unwrap();
    let (values, status, count, outcome) = run_tile(&pipeline, 0);
    assert_eq!(values, vec![10.0, 20.0]);
    assert_eq!(status, vec![ReducerStatus::Valid; 2]);
    assert_eq!(count, vec![2; 2]);
    let receipt = outcome.receipt();
    assert_eq!(receipt.candidate_fields.imagery_reads, 2);
    assert_eq!(receipt.candidate_fields.qa_reads, 2);
    assert_eq!(receipt.candidate_fields.quality_reads, 2);
    assert_eq!(receipt.candidate_fields.index_reads, 2);
    assert_eq!(receipt.stages.storage_read.calls, 8);
    assert!(receipt.memory.reusable_auxiliary_source_bytes >= 8);
}

#[test]
fn maximum_index_reads_a_typed_scalar_key_without_default_semantics() {
    let imagery_a = TiffFixture::u8("index-image-a", &[10, 11], 2, 1);
    let imagery_b = TiffFixture::u8("index-image-b", &[20, 21], 2, 1);
    let index_a = TiffFixture::u8("index-a", &[2, 9], 2, 1);
    let index_b = TiffFixture::u8("index-b", &[5, 1], 2, 1);
    let schema = CandidateRasterSchema {
        imagery_dtype: DataType::U8,
        imagery_bands: 1,
        has_validity: false,
        has_status: true,
        qa_dtype: None,
        quality_dtype: None,
        index_dtype: Some(DataType::U8),
    };
    let mut builder = CompositePipelineBuilder::new_with_schema(
        plan(
            2,
            1,
            Reducer::maximum_index(1, DataType::U8, 255.0, TiePolicy::default()).unwrap(),
        ),
        schema,
        options(2, 1),
    )
    .unwrap();
    let footprint = PixelBounds::new(0, 0, 2, 1).unwrap();
    for (imagery, index, id) in [(&imagery_a, &index_a, 1), (&imagery_b, &index_b, 2)] {
        builder
            .add_scene(scene_with_candidates(
                imagery,
                id,
                id,
                footprint,
                SceneCandidateSources {
                    index: Some(field(index)),
                    ..SceneCandidateSources::default()
                },
            ))
            .unwrap();
    }
    let pipeline = builder.seal().unwrap();
    let (values, _, count, outcome) = run_tile(&pipeline, 0);
    assert_eq!(values, vec![20.0, 11.0]);
    assert_eq!(count, vec![2; 2]);
    assert_eq!(outcome.receipt().candidate_fields.index_reads, 2);
    assert_eq!(outcome.receipt().source_windows.planned, 4);
}

#[test]
fn gap_fill_combines_explicit_validity_polarity_with_raw_qa_classes() {
    let imagery_a = TiffFixture::u8("gap-image-a", &[10, 10], 2, 1);
    let imagery_b = TiffFixture::u8("gap-image-b", &[20, 20], 2, 1);
    let validity_a = TiffFixture::u8("gap-validity-a", &[0, 1], 2, 1);
    let validity_b = TiffFixture::u8("gap-validity-b", &[1, 1], 2, 1);
    let qa_a = TiffFixture::u8("gap-qa-a", &[0, 0], 2, 1);
    let qa_b = TiffFixture::u8("gap-qa-b", &[1, 1], 2, 1);
    let schema = CandidateRasterSchema {
        imagery_dtype: DataType::U8,
        imagery_bands: 1,
        has_validity: true,
        has_status: true,
        qa_dtype: Some(DataType::U8),
        quality_dtype: None,
        index_dtype: None,
    };
    let mut builder = CompositePipelineBuilder::new_with_schema(
        plan(
            2,
            1,
            Reducer::gap_fill(1, DataType::U8, 255.0, GapFillSpec::default()).unwrap(),
        ),
        schema,
        options(2, 1),
    )
    .unwrap();
    let footprint = PixelBounds::new(0, 0, 2, 1).unwrap();
    for (imagery, validity, qa, id) in [
        (&imagery_a, &validity_a, &qa_a, 1),
        (&imagery_b, &validity_b, &qa_b, 2),
    ] {
        builder
            .add_scene(scene_with_candidates(
                imagery,
                id,
                id,
                footprint,
                SceneCandidateSources {
                    validity: Some(
                        SceneValiditySource::new(
                            field(validity),
                            SceneValidityRule::NonZeroIsValid,
                        )
                        .unwrap(),
                    ),
                    qa: Some(field(qa)),
                    ..SceneCandidateSources::default()
                },
            ))
            .unwrap();
    }
    let pipeline = builder.seal().unwrap();
    let (values, status, count, outcome) = run_tile(&pipeline, 0);
    assert_eq!(values, vec![20.0, 10.0]);
    assert_eq!(status, vec![ReducerStatus::Valid; 2]);
    assert_eq!(count, vec![1, 2]);
    let receipt = outcome.receipt();
    assert_eq!(receipt.candidate_fields.validity_reads, 2);
    assert_eq!(receipt.candidate_fields.qa_reads, 2);
    assert_eq!(receipt.stages.storage_read.calls, 6);
    assert!(receipt.memory.reusable_candidate_validity_bytes > 0);
}

#[cfg(feature = "orthorect")]
#[test]
fn file_pipelines_validate_complete_dem_crs_meaning() {
    use cugeo_raster::{Error, OrthorectifyFileOptions, OrthorectifyFilePlan};

    let (width, height) = (2, 1);
    let pixels = [3u8, 10];
    let image = TiffFixture::raw("crs-image", &geotiff_strip(width, height, 8, 1, &pixels));
    let dem_bytes = geotiff_strip(width, height, 32, 3, &[0; 8]);
    let mut missing_crs = dem_bytes.clone();
    let entry_count = u16::from_le_bytes(missing_crs[8..10].try_into().unwrap()) as usize;
    for entry in missing_crs[10..10 + entry_count * 12].chunks_exact_mut(12) {
        if u16::from_le_bytes(entry[..2].try_into().unwrap()) == 34735 {
            entry[..2].copy_from_slice(&65000u16.to_le_bytes());
        }
    }
    // The WGS84 ellipsoid and Greenwich longitude/latitude degree axes define
    // the same AlwaysXY coordinates as the stored latitude/longitude CRS.
    let lonlat_wkt = r#"GEOGCRS["WGS84 longitude latitude",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],CS[ellipsoidal,2],AXIS["longitude",east,ORDER[1]],AXIS["latitude",north,ORDER[2]],ANGLEUNIT["degree",0.0174532925199433]]"#;
    for (label, terrain_crs, bytes, expected) in [
        ("equivalent", lonlat_wkt, &dem_bytes, None),
        ("mismatch", "EPSG:3857", &dem_bytes, Some(1)),
        ("missing", lonlat_wkt, &missing_crs, Some(2)),
    ] {
        let dem = TiffFixture::raw(label, bytes);
        let ortho = orthorect_plan_with_terrain_crs(width, height, 1, terrain_crs);
        let standalone = OrthorectifyFilePlan::open(
            Arc::clone(&ortho),
            image._file.path(),
            dem._file.path(),
            OrthorectifyFileOptions::host_native(
                TileShape::new(width, height).unwrap(),
                TileShape::new(1, 1).unwrap(),
                cugeo_raster::FileWarpOptions::default().memory_budget_bytes,
            )
            .unwrap(),
        );
        let mut builder = CompositePipelineBuilder::new(
            plan(
                width,
                height,
                Reducer::first_valid(1, DataType::U8, 255.0).unwrap(),
            ),
            options(width, height),
        )
        .unwrap();
        let composite = builder.add_orthorectified_scene(
            scene(
                &image,
                1,
                1,
                SceneGeometry::orthorectify(ortho),
                PixelBounds::new(0, 0, width, height).unwrap(),
            ),
            Arc::clone(&dem.source),
            0,
        );
        match expected {
            None => {
                let standalone = standalone.unwrap();
                let mut output = [255u8; 2];
                let mut status = [cugeo_raster::PixelStatus::SensorFailure; 2];
                let mut validity = [0u8];
                standalone
                    .execute_host(
                        unsafe {
                            cugeo_raster::RasterMut::from_raw(
                                output.as_mut_ptr(),
                                output.len(),
                                width,
                                height,
                                1,
                                width,
                                1,
                                1,
                                DataType::U8,
                            )
                            .unwrap()
                        },
                        Some(&mut validity),
                        &mut status,
                        None,
                    )
                    .unwrap();
                assert_eq!(output, pixels);
                assert_eq!(status, [cugeo_raster::PixelStatus::Valid; 2]);
                assert_eq!(validity[0] & 3, 3);
                composite.unwrap();
                let (values, status, count, _) = run_tile(&builder.seal().unwrap(), 0);
                assert_eq!(values, [3.0, 10.0]);
                assert_eq!(status, [ReducerStatus::Valid; 2]);
                assert_eq!(count, [1; 2]);
            }
            Some(code) => {
                let first = standalone.err().expect(label);
                let second = composite.expect_err(label);
                for error in [first, second] {
                    assert!(
                        matches!(
                            (code, error),
                            (1, Error::InvalidArgument(_)) | (2, Error::Unsupported(_))
                        ),
                        "{label}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "orthorect")]
#[test]
fn orthorect_adapter_reads_exact_dem_then_image_rois_into_the_compositor() {
    let (width, height) = (4usize, 2usize);
    let image_pixels = (0..width * height)
        .map(|value| (value * 7 + 3) as u8)
        .collect::<Vec<_>>();
    let image = TiffFixture::raw(
        "ortho-image",
        &geotiff_strip(width, height, 8, 1, &image_pixels),
    );
    let mut dem_pixels = Vec::with_capacity(width * height * 4);
    for value in 0..width * height {
        dem_pixels.extend((value as f32).to_le_bytes());
    }
    let dem = TiffFixture::raw(
        "ortho-dem",
        &geotiff_strip(width, height, 32, 3, &dem_pixels),
    );
    let ortho = orthorect_plan(width, height);
    let mut builder = CompositePipelineBuilder::new(
        plan(
            width,
            height,
            Reducer::first_valid(1, DataType::U8, 255.0).unwrap(),
        ),
        options(2, 1),
    )
    .unwrap();
    builder
        .add_orthorectified_scene(
            scene(
                &image,
                1,
                1,
                SceneGeometry::orthorectify(ortho),
                PixelBounds::new(0, 0, width, height).unwrap(),
            ),
            Arc::clone(&dem.source),
            0,
        )
        .unwrap();
    let pipeline = builder.seal().unwrap();
    let (values, status, count, outcome) = run_tile(&pipeline, 0);
    assert_eq!(values, vec![3.0, 10.0]);
    assert_eq!(status, vec![ReducerStatus::Valid; 2]);
    assert_eq!(count, vec![1; 2]);
    let receipt = outcome.receipt();
    assert_eq!(receipt.geometry.orthorect_host_candidates, 1);
    assert_eq!(receipt.source_windows.planned, 2);
    assert_eq!(receipt.source_windows.maximum_pixels, 2);
    assert_eq!(receipt.stages.storage_read.calls, 2);
    assert_eq!(receipt.stages.geometry.calls, 1);
    assert!(receipt.memory.reusable_orthorect_geometry_bytes > 0);
    assert!(!receipt.gpu_used);
    assert!(!receipt.fallback_used);
}

#[cfg(feature = "orthorect")]
#[test]
fn orthorect_maps_ordered_imagery_and_explicit_validity_from_one_geometry_view() {
    let (width, height) = (4usize, 2usize);
    let red = TiffFixture::raw(
        "ortho-ordered-red",
        &geotiff_strip(width, height, 8, 1, &(1u8..=8).collect::<Vec<_>>()),
    );
    let nir = TiffFixture::raw(
        "ortho-ordered-nir",
        &geotiff_strip(width, height, 8, 1, &(11u8..=18).collect::<Vec<_>>()),
    );
    let validity = TiffFixture::raw(
        "ortho-ordered-validity",
        &geotiff_strip(width, height, 8, 1, &[0, 1, 0, 0, 0, 0, 0, 0]),
    );
    let mut dem_pixels = Vec::with_capacity(width * height * 4);
    for value in 0..width * height {
        dem_pixels.extend((value as f32).to_le_bytes());
    }
    let dem = TiffFixture::raw(
        "ortho-ordered-dem",
        &geotiff_strip(width, height, 32, 3, &dem_pixels),
    );
    let schema = CandidateRasterSchema {
        imagery_dtype: DataType::U8,
        imagery_bands: 2,
        has_validity: true,
        has_status: true,
        qa_dtype: None,
        quality_dtype: None,
        index_dtype: None,
    };
    let mut builder = CompositePipelineBuilder::new_with_schema(
        plan_with_bands(
            width,
            height,
            2,
            Reducer::first_valid(2, DataType::U8, 255.0).unwrap(),
        ),
        schema,
        options(2, 1),
    )
    .unwrap();
    let imagery = SceneImagerySource::ordered_fields(vec![field(&red), field(&nir)]).unwrap();
    let source =
        SceneSource::native_tiff_fields(imagery).with_candidate_sources(SceneCandidateSources {
            validity: Some(
                SceneValiditySource::new(
                    mapped_field(&validity, Interpolation::Nearest),
                    SceneValidityRule::ZeroIsValid,
                )
                .unwrap(),
            ),
            ..SceneCandidateSources::default()
        });
    builder
        .add_orthorectified_scene(
            SceneRegistration {
                id: SceneId::new(1),
                ordinal: SceneOrdinal::new(1),
                acquisition_time: Some(SceneTimestamp::from_unix_nanoseconds(1)),
                source,
                geometry: SceneGeometry::orthorectify(orthorect_plan_with_bands(width, height, 2)),
                footprint: PixelBounds::new(0, 0, width, height).unwrap(),
                footprint_precision: FootprintPrecision::ExactRectangle,
            },
            Arc::clone(&dem.source),
            0,
        )
        .unwrap();
    let pipeline = builder.seal().unwrap();
    let tile = pipeline.schedule().tiles[0].region;
    assert_eq!((tile.width, tile.height), (2, 1));
    let mut values = vec![-1.0; 4];
    let mut output_validity = vec![0; 1];
    let mut status = vec![ReducerStatus::NumericalFailure; 2];
    let mut count = vec![u64::MAX; 2];
    let outcome = {
        let mut output =
            CompositeOutputMut::new(&mut values, &mut output_validity, &mut status, &mut count);
        pipeline.execute_host_tile_at(0, &mut output, None).unwrap()
    };
    assert_eq!(values, vec![1.0, 11.0, 255.0, 255.0]);
    assert_eq!(
        status,
        vec![ReducerStatus::Valid, ReducerStatus::NoObservations]
    );
    assert_eq!(count, vec![1, 0]);
    let receipt = outcome.receipt();
    assert_eq!(receipt.candidate_fields.imagery_reads, 2);
    assert_eq!(receipt.candidate_fields.validity_reads, 1);
    assert_eq!(receipt.candidate_fields.mapped_nearest_reads, 1);
    assert_eq!(receipt.stages.storage_read.calls, 4);
    assert_eq!(receipt.source_windows.maximum_pixels, 2);
    assert!(receipt.memory.reusable_auxiliary_source_bytes >= 8);
}

#[cfg(feature = "orthorect")]
#[test]
fn orthorect_exact_post_geometry_budget_recursively_splits_to_minimum() {
    let (width, height, bands) = (4usize, 2usize, 8usize);
    let imagery = (0..bands)
        .map(|band| {
            TiffFixture::raw(
                &format!("ortho-split-band-{band}"),
                &geotiff_strip(width, height, 8, 1, &vec![band as u8 + 1; width * height]),
            )
        })
        .collect::<Vec<_>>();
    let mut dem_pixels = Vec::with_capacity(width * height * 4);
    for value in 0..width * height {
        dem_pixels.extend((value as f32).to_le_bytes());
    }
    let dem = TiffFixture::raw(
        "ortho-split-dem",
        &geotiff_strip(width, height, 32, 3, &dem_pixels),
    );
    let build = |budget: usize| {
        let mut builder = CompositePipelineBuilder::new(
            plan_with_bands(
                width,
                height,
                bands,
                Reducer::first_valid(bands, DataType::U8, 255.0).unwrap(),
            ),
            CompositePipelineOptions::new(
                budget,
                TileShape::new(width, height).unwrap(),
                TileShape::new(1, 1).unwrap(),
            )
            .unwrap()
            .with_allocator_slack_bytes(0),
        )
        .unwrap();
        let fields = imagery.iter().map(field).collect::<Vec<_>>();
        let source =
            SceneSource::native_tiff_fields(SceneImagerySource::ordered_fields(fields).unwrap());
        builder
            .add_orthorectified_scene(
                SceneRegistration {
                    id: SceneId::new(1),
                    ordinal: SceneOrdinal::new(1),
                    acquisition_time: Some(SceneTimestamp::from_unix_nanoseconds(1)),
                    source,
                    geometry: SceneGeometry::orthorectify(orthorect_plan_with_bands(
                        width, height, bands,
                    )),
                    footprint: PixelBounds::new(0, 0, width, height).unwrap(),
                    footprint_precision: FootprintPrecision::ExactRectangle,
                },
                Arc::clone(&dem.source),
                0,
            )
            .unwrap();
        builder.seal().unwrap()
    };
    let execute = |pipeline: &cugeo_raster::composite_pipeline::CompositePipeline| {
        let mut values = vec![-1.0; width * height * bands];
        let mut validity = vec![0; (width * height).div_ceil(8)];
        let mut status = vec![ReducerStatus::NumericalFailure; width * height];
        let mut count = vec![u64::MAX; width * height];
        let outcome = {
            let mut output =
                CompositeOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
            pipeline.execute_host_tile_at(0, &mut output, None).unwrap()
        };
        (values, outcome)
    };

    let roomy = build(4 * 1024 * 1024);
    let static_peak = roomy.schedule().tiles[0].bytes.peak_live_bytes;
    let (_, roomy_outcome) = execute(&roomy);
    let exact_peak = roomy_outcome.receipt().memory.planned_peak_live_bytes;
    assert!(exact_peak > static_peak);

    let bounded = build(static_peak);
    assert_eq!(bounded.schedule().tiles.len(), 1);
    let (values, outcome) = execute(&bounded);
    let expected_pixel = (1..=bands).map(|value| value as f64).collect::<Vec<_>>();
    assert_eq!(values, expected_pixel.repeat(width * height));
    assert!(outcome.receipt().geometry.orthorect_dynamic_splits > 0);
    assert!(outcome.receipt().geometry.orthorect_dynamic_capacity_probes > 2);
    assert!(outcome.receipt().memory.planned_peak_live_bytes <= static_peak);
}

#[cfg(feature = "orthorect")]
#[test]
fn orthorect_minimum_dynamic_roi_failure_has_named_active_payload_breakdown() {
    let (width, height, bands) = (2usize, 1usize, 16usize);
    let imagery = (0..bands)
        .map(|band| {
            TiffFixture::raw(
                &format!("ortho-minimum-band-{band}"),
                &geotiff_strip(width, height, 8, 1, &vec![band as u8; width * height]),
            )
        })
        .collect::<Vec<_>>();
    let dem = TiffFixture::raw(
        "ortho-minimum-dem",
        &geotiff_strip(width, height, 32, 3, &[0; 8]),
    );
    let build = |budget: usize| {
        let mut builder = CompositePipelineBuilder::new(
            plan_with_bands(
                width,
                height,
                bands,
                Reducer::first_valid(bands, DataType::U8, 255.0).unwrap(),
            ),
            CompositePipelineOptions::new(
                budget,
                TileShape::new(width, height).unwrap(),
                TileShape::new(1, 1).unwrap(),
            )
            .unwrap()
            .with_allocator_slack_bytes(0),
        )
        .unwrap();
        let source = SceneSource::native_tiff_fields(
            SceneImagerySource::ordered_fields(imagery.iter().map(field).collect()).unwrap(),
        );
        builder
            .add_orthorectified_scene(
                SceneRegistration {
                    id: SceneId::new(1),
                    ordinal: SceneOrdinal::new(1),
                    acquisition_time: Some(SceneTimestamp::from_unix_nanoseconds(1)),
                    source,
                    geometry: SceneGeometry::orthorectify(orthorect_plan_with_bands(
                        width, height, bands,
                    )),
                    footprint: PixelBounds::new(0, 0, width, height).unwrap(),
                    footprint_precision: FootprintPrecision::ExactRectangle,
                },
                Arc::clone(&dem.source),
                0,
            )
            .unwrap();
        builder.seal().unwrap()
    };
    let roomy = build(4 * 1024 * 1024);
    let static_peak = roomy.schedule().tiles[0].bytes.peak_live_bytes;
    let bounded = build(static_peak);
    let mut values = vec![-1.0; width * height * bands];
    let mut validity = vec![0; 1];
    let mut status = vec![ReducerStatus::NumericalFailure; width * height];
    let mut count = vec![u64::MAX; width * height];
    let error = {
        let mut output =
            CompositeOutputMut::new(&mut values, &mut validity, &mut status, &mut count);
        bounded
            .execute_host_tile_at(0, &mut output, None)
            .unwrap_err()
    };
    let message = error.to_string();
    assert!(message.contains("minimum W1 tile"));
    assert!(message.contains("active-payload"));
    assert!(message.contains("breakdown"));
    assert!(message.contains("source-roi"));
    assert!(message.contains("native-tiff-transient"));
    assert_eq!(values, vec![-1.0; width * height * bands]);
}

#[test]
fn minimum_tile_budget_failure_contains_the_named_live_breakdown() {
    let fixture = TiffFixture::u8("budget", &[1], 1, 1);
    let tiny = CompositePipelineOptions::new(
        1,
        TileShape::new(1, 1).unwrap(),
        TileShape::new(1, 1).unwrap(),
    )
    .unwrap()
    .with_allocator_slack_bytes(0);
    let mut builder = CompositePipelineBuilder::new(
        plan(1, 1, Reducer::first_valid(1, DataType::U8, 255.0).unwrap()),
        tiny,
    )
    .unwrap();
    builder
        .add_scene(scene(
            &fixture,
            1,
            1,
            SceneGeometry::already_aligned(),
            PixelBounds::new(0, 0, 1, 1).unwrap(),
        ))
        .unwrap();
    let error = builder.seal().unwrap_err();
    let message = error.to_string();
    assert!(message.contains("breakdown"));
    assert!(message.contains("reducer-state"));
    assert!(message.contains("mapped-native-candidate"));
    assert!(message.contains("native-tiff-transient"));
}

mod bilinear_edges;

mod reproject_edges {
    use super::bilinear_edges::Case;
    include!("bilinear_edges/reproject_cases.rs");
}

#[test]
fn mapped_index_reprojection_edges_select_the_gdal_winner() {
    bilinear_edges::check_host((1, 1));
    for case in reproject_edges::CASES {
        let [sh, sw] = case.source_shape;
        let [dh, dw] = case.destination_shape;
        let index = TiffFixture::u8(
            "edge-index",
            &case.source.iter().map(|v| *v as u8).collect::<Vec<_>>(),
            sw,
            sh,
        );
        let threshold = TiffFixture::u8("edge-threshold", &vec![25; sw * sh], sw, sh);
        let first = TiffFixture::u8("edge-first", &vec![1; sw * sh], sw, sh);
        let second = TiffFixture::u8("edge-second", &vec![2; sw * sh], sw, sh);
        let schema = CandidateRasterSchema {
            imagery_dtype: DataType::U8,
            imagery_bands: 1,
            has_validity: false,
            has_status: true,
            qa_dtype: None,
            quality_dtype: None,
            index_dtype: Some(DataType::U8),
        };
        let composite = CompositePlan::new(
            GridSchema::new(
                dw,
                dh,
                1,
                DataType::U8,
                case.transform,
                Some(reproject_edges::DESTINATION_EPSG),
            )
            .unwrap(),
            RasterSchema::new(1, DataType::U8).unwrap(),
            Reducer::maximum_index(1, DataType::U8, 255.0, TiePolicy::default()).unwrap(),
            CompositePolicy::default(),
            OutputProducts::default(),
        )
        .unwrap();
        let mut builder =
            CompositePipelineBuilder::new_with_schema(composite, schema, options(1, 1)).unwrap();
        for (image, key, ordinal) in [(&first, &index, 1), (&second, &threshold, 2)] {
            let reproject = ReprojectPlan::new(
                GeoGrid::new(sw, sh, reproject_edges::SOURCE_GRID).unwrap(),
                &format!("EPSG:{}", reproject_edges::SOURCE_EPSG),
                GeoGrid::new(dw, dh, case.transform).unwrap(),
                &format!("EPSG:{}", reproject_edges::DESTINATION_EPSG),
                1,
                DataType::U8,
                WarpOptions {
                    nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                    invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                    interpolation: Interpolation::Nearest,
                    source_nodata: None,
                    output_fill: 255.0,
                },
                None,
            )
            .unwrap();
            let mut registration = scene(
                image,
                ordinal,
                ordinal,
                SceneGeometry::reproject(Arc::new(reproject)),
                PixelBounds::new(0, 0, dw, dh).unwrap(),
            );
            registration.source =
                registration
                    .source
                    .with_candidate_sources(SceneCandidateSources {
                        index: Some(mapped_field(key, Interpolation::Bilinear)),
                        ..SceneCandidateSources::default()
                    });
            builder.add_scene(registration).unwrap();
        }
        let pipeline = builder.seal().unwrap();
        for (tile_index, tile) in pipeline.schedule().tiles.iter().enumerate() {
            let index = tile.region.y * dw + tile.region.x;
            let expected = if case.values[index].round_ties_even() >= 25.0 {
                1.0
            } else {
                2.0
            };
            let (values, status, count, _) = run_tile(&pipeline, tile_index);
            assert!(
                (values[0] - expected).abs() <= f64::from(reproject_edges::ABSOLUTE_TOLERANCE),
                "{} pixel {index}: {:?}",
                case.name,
                values
            );
            assert_eq!(
                status,
                [ReducerStatus::Valid],
                "{} pixel {index}",
                case.name
            );
            assert_eq!(count, [2], "{} pixel {index}", case.name);
        }
    }
}
