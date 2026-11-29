// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::composite_pipeline::{
    CompositePipeline, CompositePipelineBuilder, CompositePipelineOptions, PipelineHostOutcome,
};
use cugeo_raster::{
    AffinePlan, CandidateRasterSchema, CompositeOutputMut, CompositePixelStatus, CompositePlan,
    CompositePolicy, DataType, FootprintPrecision, GridSchema, Interpolation, OutputProducts,
    PixelBounds, RasterMut, RasterSchema, RasterSource, Reducer, SceneCandidateSources,
    SceneGeometry, SceneId, SceneImagerySource, SceneOrdinal, SceneRasterFieldSource,
    SceneRegistration, SceneSource, SceneTimestamp, SceneValidityRule, SceneValiditySource,
    TileShape, UpstreamFailurePolicy, WarpOptions,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const WIDTH: usize = 192;
const HEIGHT: usize = 192;
const BANDS: usize = 2;
const PIXELS: usize = WIDTH * HEIGHT;
const QA_REJECT_MASK: u16 = 0x003f;
const NO_ORACLE_PROVENANCE: u16 = u16::MAX;
const ACTIVE_PAYLOAD_BUDGET: usize = 640 * 1024;

#[derive(Clone, Copy)]
struct SceneDefinition {
    ordinal: u64,
    scene_id: u64,
    timestamp_ns: i64,
    date: &'static str,
    source_x_offset: f64,
}

const SCENES: [SceneDefinition; 3] = [
    SceneDefinition {
        ordinal: 0,
        scene_id: 20_190_828,
        timestamp_ns: 1_567_018_897_429_983_000,
        date: "20190828",
        source_x_offset: 0.0,
    },
    SceneDefinition {
        ordinal: 1,
        scene_id: 20_191_015,
        timestamp_ns: 1_571_166_109_611_220_000,
        date: "20191015",
        source_x_offset: 60.0,
    },
    SceneDefinition {
        ordinal: 2,
        scene_id: 20_191_031,
        timestamp_ns: 1_572_548_509_552_489_000,
        date: "20191031",
        source_x_offset: 60.0,
    },
];

#[derive(Debug)]
struct Oracle {
    values: Vec<u16>,
    scene_ordinal: Vec<u16>,
    count: Vec<u16>,
    status: Vec<u8>,
}

#[derive(Debug)]
struct Actual {
    values: Vec<u16>,
    validity: Vec<bool>,
    status: Vec<u8>,
    count: Vec<u64>,
    scene_id: Vec<u64>,
    timestamp: Vec<i64>,
    scene_ordinal: Vec<u64>,
    candidate_order_hash: u64,
    valid_pixels: u64,
    no_observation_pixels: u64,
}

#[derive(Clone, Copy)]
enum Selection {
    First,
    Last,
}

impl Selection {
    fn name(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Last => "last",
        }
    }

    fn reducer(self) -> Reducer {
        match self {
            Self::First => Reducer::first_valid(BANDS, DataType::U16, 0.0),
            Self::Last => Reducer::last_valid(BANDS, DataType::U16, 0.0),
        }
        .expect("valid real-fixture reducer")
    }
}

#[test]
fn real_landsat_affine_file_pipeline_matches_committed_oracles_with_bounded_payload() {
    let fixture = fixture_directory();
    let count = read_u16_tiff(&fixture.join("oracle_valid_count_u16.tif"), 1);
    let status = read_u8_tiff(&fixture.join("oracle_status_u8.tif"), 1);

    let mut common_order_hash = None;
    for selection in [Selection::First, Selection::Last] {
        let oracle = Oracle {
            values: read_u16_tiff(
                &fixture.join(format!("oracle_{}_valid_values_u16.tif", selection.name())),
                BANDS,
            ),
            scene_ordinal: read_u16_tiff(
                &fixture.join(format!(
                    "oracle_{}_valid_provenance_u16.tif",
                    selection.name()
                )),
                1,
            ),
            count: count.clone(),
            status: status.clone(),
        };
        let pipeline = build_pipeline(&fixture, selection);
        assert_library_driver_contract(&pipeline);
        let actual = execute_and_stitch(&pipeline);
        assert_oracle(selection, &oracle, &actual);
        if let Some(expected) = common_order_hash {
            assert_eq!(actual.candidate_order_hash, expected);
        } else {
            common_order_hash = Some(actual.candidate_order_hash);
        }
    }
}

#[test]
fn committed_first_and_last_oracle_provenance_is_internally_consistent() {
    let fixture = fixture_directory();
    let first = read_u16_tiff(&fixture.join("oracle_first_valid_provenance_u16.tif"), 1);
    let last = read_u16_tiff(&fixture.join("oracle_last_valid_provenance_u16.tif"), 1);
    let count = read_u16_tiff(&fixture.join("oracle_valid_count_u16.tif"), 1);
    let status = read_u8_tiff(&fixture.join("oracle_status_u8.tif"), 1);
    for pixel in 0..PIXELS {
        match count[pixel] {
            0 => {
                assert_eq!(status[pixel], CompositePixelStatus::NoObservations as u8);
                assert_eq!(first[pixel], NO_ORACLE_PROVENANCE);
                assert_eq!(last[pixel], NO_ORACLE_PROVENANCE);
            }
            1 => {
                assert_eq!(status[pixel], CompositePixelStatus::Valid as u8);
                assert_eq!(first[pixel], last[pixel]);
                assert!(matches!(first[pixel], 0 | 2));
            }
            2 => {
                assert_eq!(status[pixel], CompositePixelStatus::Valid as u8);
                assert_eq!(first[pixel], 0);
                assert_eq!(last[pixel], 2);
            }
            observations => panic!("unexpected valid count {observations} at pixel {pixel}"),
        }
    }
}

fn build_pipeline(fixture: &Path, selection: Selection) -> CompositePipeline {
    let policy = CompositePolicy {
        upstream_failures: UpstreamFailurePolicy::CollapseIntoInvalid,
        ..CompositePolicy::default()
    };
    let products = OutputProducts {
        scene_id: true,
        timestamp: true,
        scene_ordinal: true,
        selected_key: false,
        uncertainty: false,
    };
    let plan = CompositePlan::new(
        GridSchema::new(
            WIDTH,
            HEIGHT,
            BANDS,
            DataType::U16,
            [496_785.0, 30.0, 0.0, 5_435_415.0, 0.0, -30.0],
            Some(32_610),
        )
        .unwrap(),
        RasterSchema::new(BANDS, DataType::U16).unwrap(),
        selection.reducer(),
        policy,
        products,
    )
    .unwrap();
    let schema = CandidateRasterSchema {
        imagery_dtype: DataType::U16,
        imagery_bands: BANDS,
        has_validity: true,
        has_status: true,
        qa_dtype: None,
        quality_dtype: None,
        index_dtype: None,
    };
    let options = CompositePipelineOptions::new(
        ACTIVE_PAYLOAD_BUDGET,
        TileShape::new(73, 61).unwrap(),
        TileShape::new(8, 8).unwrap(),
    )
    .unwrap()
    .with_allocator_slack_bytes(16 * 1024);
    let mut builder = CompositePipelineBuilder::new_with_schema(plan, schema, options).unwrap();

    // Register in reverse to prove that sealing, rather than insertion order,
    // establishes the immutable candidate sequence.
    for scene in SCENES.into_iter().rev() {
        builder.add_scene(build_scene(fixture, scene)).unwrap();
    }
    let pipeline = builder.seal().unwrap();
    let actual_order = pipeline
        .registry()
        .scenes()
        .iter()
        .map(|scene| (scene.ordinal().get(), scene.id().get()))
        .collect::<Vec<_>>();
    assert_eq!(
        actual_order,
        SCENES
            .iter()
            .map(|scene| (scene.ordinal, scene.scene_id))
            .collect::<Vec<_>>()
    );
    pipeline
}

fn build_scene(fixture: &Path, scene: SceneDefinition) -> SceneRegistration {
    let red = open_field(&fixture.join(format!(
        "scene_{}_{}_red_u16.tif",
        scene.ordinal, scene.date
    )));
    let nir = open_field(&fixture.join(format!(
        "scene_{}_{}_nir08_u16.tif",
        scene.ordinal, scene.date
    )));
    let qa = open_mapped_field(&fixture.join(format!(
        "scene_{}_{}_qa_pixel_u16.tif",
        scene.ordinal, scene.date
    )));
    let imagery = SceneImagerySource::ordered_fields(vec![red, nir]).unwrap();
    let validity = SceneValiditySource::new(
        qa,
        SceneValidityRule::MaskedBitsClearAreValid {
            mask: QA_REJECT_MASK,
        },
    )
    .unwrap();
    let source =
        SceneSource::native_tiff_fields(imagery).with_candidate_sources(SceneCandidateSources {
            validity: Some(validity),
            ..SceneCandidateSources::default()
        });
    let geometry = SceneGeometry::affine(Arc::new(
        AffinePlan::new(
            256,
            256,
            WIDTH,
            HEIGHT,
            BANDS,
            DataType::U16,
            [scene.source_x_offset, 1.0, 0.0, 0.0, 0.0, 1.0],
            WarpOptions {
                nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Nearest,
                source_nodata: None,
                output_fill: 0.0,
            },
        )
        .unwrap(),
    ));
    SceneRegistration {
        id: SceneId::new(scene.scene_id),
        ordinal: SceneOrdinal::new(scene.ordinal),
        acquisition_time: Some(SceneTimestamp::from_unix_nanoseconds(scene.timestamp_ns)),
        source,
        geometry,
        footprint: PixelBounds::new(0, 0, WIDTH, HEIGHT).unwrap(),
        footprint_precision: FootprintPrecision::ExactRectangle,
    }
}

fn open_field(path: &Path) -> SceneRasterFieldSource {
    open_field_with_mapping(path, false)
}

fn open_mapped_field(path: &Path) -> SceneRasterFieldSource {
    open_field_with_mapping(path, true)
}

fn open_field_with_mapping(path: &Path, mapped: bool) -> SceneRasterFieldSource {
    let source = Arc::new(RasterSource::open(path).unwrap());
    assert_eq!(source.info().images.len(), 1, "{}", path.display());
    assert_eq!(source.info().images[0].width, 256, "{}", path.display());
    assert_eq!(source.info().images[0].height, 256, "{}", path.display());
    assert_eq!(source.info().images[0].bands, 1, "{}", path.display());
    assert_eq!(source.info().images[0].dtype, Some(DataType::U16));
    assert_eq!(source.info().images[0].compression, 1);
    if mapped {
        SceneRasterFieldSource::native_tiff_mapped(source, 0, Interpolation::Nearest).unwrap()
    } else {
        SceneRasterFieldSource::native_tiff(source, 0).unwrap()
    }
}

fn assert_library_driver_contract(pipeline: &CompositePipeline) {
    let capabilities = pipeline.capabilities();
    assert!(capabilities.exact_native_roi_reads);
    assert!(capabilities.affine_host);
    assert!(capabilities.affine_candidate_scalar_sources);
    assert!(!capabilities.runtime_fallback);
    assert!(!capabilities.gpu);
    assert!(!capabilities.gds);
    assert!(pipeline.schedule().tiles.len() > 1);
    assert!(pipeline
        .schedule()
        .tiles
        .iter()
        .any(|tile| tile.region.width < 73 || tile.region.height < 61));
    assert!(pipeline.schedule().peak_live_bytes <= ACTIVE_PAYLOAD_BUDGET);
    let explanation = pipeline.explain_json();
    assert!(explanation.contains("\"orchestration_role\":\"acceptance-driver-convenience\""));
    assert!(explanation.contains("\"scene_cube\":false"));
    assert!(explanation.contains("\"fallback\":false"));
    assert!(explanation.contains("\"affine_candidate_scalar_sources\":true"));
    assert!(!explanation.to_ascii_lowercase().contains("gdal"));
}

fn execute_and_stitch(pipeline: &CompositePipeline) -> Actual {
    let mut actual = Actual {
        values: vec![u16::MAX; PIXELS * BANDS],
        validity: vec![false; PIXELS],
        status: vec![u8::MAX; PIXELS],
        count: vec![u64::MAX; PIXELS],
        scene_id: vec![0; PIXELS],
        timestamp: vec![0; PIXELS],
        scene_ordinal: vec![0; PIXELS],
        candidate_order_hash: 0,
        valid_pixels: 0,
        no_observation_pixels: 0,
    };
    let mut order_hash = None;
    for tile_index in 0..pipeline.schedule().tiles.len() {
        let region = pipeline.schedule().tiles[tile_index].region;
        let tile_pixels = region.width * region.height;
        let mut values = vec![-1.0; tile_pixels * BANDS];
        let mut validity = vec![0xa5; tile_pixels.div_ceil(8)];
        let mut status = vec![CompositePixelStatus::NumericalFailure; tile_pixels];
        let mut count = vec![u64::MAX; tile_pixels];
        let mut scene_id = vec![0; tile_pixels];
        let mut timestamp = vec![0; tile_pixels];
        let mut scene_ordinal = vec![0; tile_pixels];
        let outcome = {
            let mut output = CompositeOutputMut::new_with_composite_status(
                &mut values,
                &mut validity,
                &mut status,
                &mut count,
            );
            output.scene_id = Some(&mut scene_id);
            output.timestamp = Some(&mut timestamp);
            output.scene_ordinal = Some(&mut scene_ordinal);
            pipeline
                .execute_host_tile_at(tile_index, &mut output, None)
                .unwrap()
        };
        let receipt = match outcome {
            PipelineHostOutcome::Completed(receipt) => receipt,
            PipelineHostOutcome::Cancelled(_) => panic!("uncancelled fixture execution cancelled"),
        };
        assert_eq!(receipt.sealed_scene_count, SCENES.len());
        assert_eq!(receipt.overlapping_scene_count, SCENES.len());
        assert_eq!(receipt.required_passes, 1);
        assert_eq!(receipt.geometry.affine_host_candidates, SCENES.len() as u64);
        assert_eq!(
            receipt.candidate_fields.imagery_reads,
            (SCENES.len() * BANDS) as u64
        );
        assert_eq!(receipt.candidate_fields.validity_reads, SCENES.len() as u64);
        assert_eq!(receipt.candidate_fields.qa_reads, 0);
        assert_eq!(receipt.candidate_fields.quality_reads, 0);
        assert_eq!(receipt.candidate_fields.index_reads, 0);
        assert_eq!(receipt.backpressure.capacity_candidates, 1);
        assert_eq!(receipt.backpressure.maximum_in_flight_candidates, 1);
        assert_eq!(
            receipt.backpressure.submission_boundaries,
            SCENES.len() as u64
        );
        assert_eq!(receipt.memory.budget_bytes, ACTIVE_PAYLOAD_BUDGET);
        assert!(receipt.memory.planned_peak_live_bytes <= receipt.memory.budget_bytes);
        assert!(!receipt.spill_used);
        assert!(!receipt.fallback_used);
        assert!(!receipt.gpu_used);
        assert!(!receipt.gds_used);
        assert_eq!(receipt.storage_backend, "native-file");
        assert_eq!(receipt.container_backend, "native-tiff");
        assert_eq!(receipt.decode_backend, "native-tiff-uncompressed");
        assert_eq!(receipt.output_residency, "host");
        let composite = receipt
            .composite
            .as_ref()
            .expect("completed composite receipt");
        assert_eq!(composite.candidate_submissions, SCENES.len() as u64);
        actual.valid_pixels += composite.output_valid_pixels;
        actual.no_observation_pixels += composite.output_no_observations;
        match order_hash {
            Some(expected) => assert_eq!(receipt.candidate_order_hash, expected),
            None => order_hash = Some(receipt.candidate_order_hash),
        }

        for row in 0..region.height {
            for column in 0..region.width {
                let local = row * region.width + column;
                let global = (region.y + row) * WIDTH + region.x + column;
                for band in 0..BANDS {
                    let value = values[local * BANDS + band];
                    assert_eq!(value, value as u16 as f64);
                    actual.values[global * BANDS + band] = value as u16;
                }
                actual.validity[global] = validity[local / 8] & (1 << (local % 8)) != 0;
                actual.status[global] = status[local] as u8;
                actual.count[global] = count[local];
                actual.scene_id[global] = scene_id[local];
                actual.timestamp[global] = timestamp[local];
                actual.scene_ordinal[global] = scene_ordinal[local];
            }
        }
    }
    actual.candidate_order_hash = order_hash.expect("nonempty tile schedule");
    actual
}

fn assert_oracle(selection: Selection, oracle: &Oracle, actual: &Actual) {
    assert_eq!(
        actual.values,
        oracle.values,
        "{}-valid imagery",
        selection.name()
    );
    assert_eq!(
        actual.status,
        oracle.status,
        "{}-valid status",
        selection.name()
    );
    assert_eq!(
        actual.count,
        oracle
            .count
            .iter()
            .copied()
            .map(u64::from)
            .collect::<Vec<_>>(),
        "{}-valid observation count",
        selection.name()
    );
    assert_eq!(actual.valid_pixels, 36_719);
    assert_eq!(actual.no_observation_pixels, 145);

    for pixel in 0..PIXELS {
        let valid = oracle.status[pixel] == CompositePixelStatus::Valid as u8;
        assert_eq!(actual.validity[pixel], valid, "validity pixel {pixel}");
        let ordinal = oracle.scene_ordinal[pixel];
        if ordinal == NO_ORACLE_PROVENANCE {
            assert!(
                !valid,
                "{} oracle provenance is empty at valid pixel {pixel}",
                selection.name()
            );
            assert_eq!(actual.scene_id[pixel], u64::MAX);
            assert_eq!(actual.timestamp[pixel], i64::MIN);
            assert_eq!(actual.scene_ordinal[pixel], u64::MAX);
        } else {
            let scene = SCENES[usize::from(ordinal)];
            assert!(valid);
            assert_eq!(actual.scene_ordinal[pixel], scene.ordinal);
            assert_eq!(actual.scene_id[pixel], scene.scene_id);
            assert_eq!(actual.timestamp[pixel], scene.timestamp_ns);
        }
    }
}

fn read_u16_tiff(path: &Path, bands: usize) -> Vec<u16> {
    let source = RasterSource::open(path).unwrap();
    let image = &source.info().images[0];
    assert_eq!(
        (image.width, image.height, image.bands),
        (WIDTH, HEIGHT, bands)
    );
    assert_eq!(image.dtype, Some(DataType::U16));
    let mut values = vec![0_u16; PIXELS * bands];
    let pixel_stride = bands * size_of::<u16>();
    let mut raster = unsafe {
        RasterMut::from_raw(
            values.as_mut_ptr().cast(),
            values.len() * size_of::<u16>(),
            WIDTH,
            HEIGHT,
            bands,
            WIDTH * pixel_stride,
            pixel_stride,
            size_of::<u16>(),
            DataType::U16,
        )
        .unwrap()
    };
    source
        .read_host(0, [0, 0, WIDTH, HEIGHT], &mut raster)
        .unwrap();
    values
}

fn read_u8_tiff(path: &Path, bands: usize) -> Vec<u8> {
    let source = RasterSource::open(path).unwrap();
    let image = &source.info().images[0];
    assert_eq!(
        (image.width, image.height, image.bands),
        (WIDTH, HEIGHT, bands)
    );
    assert_eq!(image.dtype, Some(DataType::U8));
    let mut values = vec![0_u8; PIXELS * bands];
    let mut raster = unsafe {
        RasterMut::from_raw(
            values.as_mut_ptr(),
            values.len(),
            WIDTH,
            HEIGHT,
            bands,
            WIDTH * bands,
            bands,
            1,
            DataType::U8,
        )
        .unwrap()
    };
    source
        .read_host(0, [0, 0, WIDTH, HEIGHT], &mut raster)
        .unwrap();
    values
}

fn fixture_directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/temporal_landsat")
}
