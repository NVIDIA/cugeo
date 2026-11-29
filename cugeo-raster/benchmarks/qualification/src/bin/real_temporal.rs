// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::composite_pipeline::{
    CompositePipeline, CompositePipelineBuilder, CompositePipelineOptions, PipelineHostOutcome,
    PipelineStagesReceipt,
};
use cugeo_raster::{
    AffinePlan, CandidateRasterSchema, CompositeOutputMut, CompositePixelStatus, CompositePlan,
    CompositePolicy, DataType, FootprintPrecision, GridSchema, Interpolation, OutputProducts,
    PixelBounds, RasterMut, RasterSchema, RasterSource, Reducer, SceneCandidateSources,
    SceneGeometry, SceneId, SceneImagerySource, SceneOrdinal, SceneRasterFieldSource,
    SceneRegistration, SceneSource, SceneTimestamp, SceneValidityRule, SceneValiditySource,
    TileShape, UpstreamFailurePolicy, WarpOptions,
};
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::Arc;
use std::time::Instant;

const WIDTH: usize = 192;
const HEIGHT: usize = 192;
const BANDS: usize = 2;
const PIXELS: usize = WIDTH * HEIGHT;
const ACTIVE_PAYLOAD_BUDGET: usize = 640 * 1024;
const QA_REJECT_MASK: u16 = 0x003f;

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

struct Arguments {
    fixture: PathBuf,
    warmup: usize,
    iterations: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Snapshot {
    values: u64,
    validity: u64,
    status: u64,
    count: u64,
    scene_id: u64,
    timestamp: u64,
    scene_ordinal: u64,
}

impl Snapshot {
    fn json(&self) -> String {
        format!(
            concat!(
                "{{\"algorithm\":\"fnv1a64-le-v1\",",
                "\"values_u16\":\"{:016x}\",\"validity_bitmap\":\"{:016x}\",",
                "\"status_u8\":\"{:016x}\",\"count_u64\":\"{:016x}\",",
                "\"scene_id_u64\":\"{:016x}\",\"timestamp_i64\":\"{:016x}\",",
                "\"scene_ordinal_u64\":\"{:016x}\"}}"
            ),
            self.values,
            self.validity,
            self.status,
            self.count,
            self.scene_id,
            self.timestamp,
            self.scene_ordinal,
        )
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct StageNanoseconds {
    planning: u128,
    storage_read: u128,
    geometry: u128,
    conversion: u128,
    accumulate: u128,
    replay_transition: u128,
    finalize: u128,
}

impl StageNanoseconds {
    fn add(&mut self, stages: PipelineStagesReceipt) {
        self.planning += stages.planning.elapsed.as_nanos();
        self.storage_read += stages.storage_read.elapsed.as_nanos();
        self.geometry += stages.geometry.elapsed.as_nanos();
        self.conversion += stages.conversion.elapsed.as_nanos();
        self.accumulate += stages.accumulate.elapsed.as_nanos();
        self.replay_transition += stages.replay_transition.elapsed.as_nanos();
        self.finalize += stages.finalize.elapsed.as_nanos();
    }

    fn json(&self) -> String {
        format!(
            concat!(
                "{{\"planning\":{},\"storage_read\":{},\"geometry_map\":{},",
                "\"native_to_accumulator_conversion\":{},\"accumulate\":{},",
                "\"replay_transition\":{},\"finalize\":{}}}"
            ),
            self.planning,
            self.storage_read,
            self.geometry,
            self.conversion,
            self.accumulate,
            self.replay_transition,
            self.finalize,
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StructuralReceipt {
    tiles: usize,
    scene_submissions: u64,
    imagery_reads: u64,
    validity_reads: u64,
    selected_file_bytes: u64,
    decoded_bytes: u64,
    order_hash: u64,
    planned_peak_live_bytes: usize,
    valid_pixels: u64,
    no_observation_pixels: u64,
}

#[derive(Clone, Debug)]
struct Run {
    complete_wall_nanoseconds: u128,
    stages: StageNanoseconds,
    snapshot: Snapshot,
    receipt: StructuralReceipt,
}

fn main() {
    match run() {
        Ok(document) => println!("{document}"),
        Err(error) => {
            eprintln!("real temporal qualification failed: {error}");
            process::exit(1);
        }
    }
}

fn run() -> Result<String, String> {
    let arguments = parse_arguments()?;
    let identity = fixture_identity(&arguments.fixture)?;
    let plan_started = Instant::now();
    let pipeline = build_pipeline(&arguments.fixture)?;
    let source_open_register_plan_seal_ns = plan_started.elapsed().as_nanos();
    verify_static_contract(&pipeline)?;
    let oracle = load_oracle(&arguments.fixture)?;

    let cold = run_once(&pipeline)?;
    verify_oracle(&oracle, &cold.snapshot)?;
    for _ in 0..arguments.warmup {
        let warmup = run_once(&pipeline)?;
        verify_rerun(&cold, &warmup)?;
    }
    let mut measured = Vec::with_capacity(arguments.iterations);
    for _ in 0..arguments.iterations {
        let run = run_once(&pipeline)?;
        verify_rerun(&cold, &run)?;
        measured.push(run);
    }
    let hwm_bytes = process_hwm_bytes();
    let output_bytes = PIXELS * BANDS * size_of::<u16>()
        + PIXELS.div_ceil(8)
        + PIXELS * size_of::<u8>()
        + PIXELS * size_of::<u64>() * 3
        + PIXELS * size_of::<i64>();
    let warmed_total = summary(
        &measured
            .iter()
            .map(|run| run.complete_wall_nanoseconds)
            .collect::<Vec<_>>(),
    );
    Ok(format!(
        concat!(
            "{{\"schema_version\":1,\"name\":\"real-landsat-last-valid-file-pipeline\",",
            "\"operation\":\"temporal-composite\",\"reducer\":\"last-valid\",",
            "\"backend\":\"host-native-tiff-uncompressed\",",
            "\"semantics\":{{\"scene_order\":\"ascending acquisition time and ordinal\",",
            "\"qa_validity\":\"QA_PIXEL bits 0..5 clear and every imagery band nonzero\",",
            "\"mapping\":\"nearest affine in EPSG:32610\",\"scene_cube\":false}},",
            "\"fixture\":{},\"grid\":{{\"shape\":[192,192,2],\"epsg\":32610,",
            "\"transform\":[496785,30,0,5435415,0,-30]}},",
            "\"timing_boundary\":{{\"source_open_register_plan_seal_nanoseconds\":{},",
            "\"complete_wall\":\"caller output allocation plus all scheduled tiles: native ROI planning/read, affine map, explicit QA, accumulate, finalize, and stitch\",",
            "\"excluded\":[\"source open, registration, planning, and sealing (reported separately)\",\"oracle read and comparison\",\"fixture SHA-256 verification\",\"output hashing\"]}},",
            "\"cold\":{{\"complete_wall_nanoseconds\":{},\"stages_nanoseconds\":{}}},",
            "\"warm\":{{\"warmup_runs\":{},\"measured_runs\":{},",
            "\"complete_wall_nanoseconds\":{},\"stages_nanoseconds\":{}}},",
            "\"correctness\":{{\"status\":\"passed\",",
            "\"reference\":\"committed offline GDAL-nearest plus NumPy oracle\",",
            "\"deterministic_reruns\":true,\"hashes\":{}}},",
            "\"receipt\":{},",
            "\"memory\":{{\"boundary\":\"active payload admitted by the sealed pipeline; full stitched caller outputs and process/runtime overhead are outside it\",",
            "\"budget_bytes\":{},\"planned_peak_active_payload_bytes\":{},",
            "\"caller_stitched_output_bytes\":{},\"process_vm_hwm_bytes\":{},",
            "\"process_vm_hwm_boundary\":\"whole qualification process high-water mark, not workload-local allocation telemetry\"}},",
            "\"runtime\":{{\"gdal\":false,\"fallback\":false,\"spill\":false,",
            "\"gpu\":false,\"gds\":false,\"maximum_in_flight_candidates\":1}}}}"
        ),
        identity,
        source_open_register_plan_seal_ns,
        cold.complete_wall_nanoseconds,
        cold.stages.json(),
        arguments.warmup,
        arguments.iterations,
        warmed_total,
        stage_summary(&measured),
        cold.snapshot.json(),
        structural_receipt_json(&cold.receipt),
        ACTIVE_PAYLOAD_BUDGET,
        cold.receipt.planned_peak_live_bytes,
        output_bytes,
        hwm_bytes.map_or_else(|| "null".into(), |bytes| bytes.to_string()),
    ))
}

fn parse_arguments() -> Result<Arguments, String> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut arguments = Arguments {
        fixture: root.join("tests/data/temporal_landsat"),
        warmup: 1,
        iterations: 5,
    };
    let mut values = env::args().skip(1);
    while let Some(argument) = values.next() {
        match argument.as_str() {
            "--fixture" => {
                arguments.fixture = PathBuf::from(
                    values
                        .next()
                        .ok_or_else(|| "--fixture needs a path".to_string())?,
                );
            }
            "--warmup" => arguments.warmup = parse_count("--warmup", values.next())?,
            "--iterations" => {
                arguments.iterations = parse_count("--iterations", values.next())?;
                if arguments.iterations == 0 {
                    return Err("--iterations must be nonzero".into());
                }
            }
            "--help" | "-h" => {
                println!("usage: real_temporal [--fixture PATH] [--warmup N] [--iterations N]");
                process::exit(0);
            }
            _ => return Err(format!("unknown argument {argument}")),
        }
    }
    Ok(arguments)
}

fn parse_count(label: &str, value: Option<String>) -> Result<usize, String> {
    value
        .ok_or_else(|| format!("{label} needs a value"))?
        .parse()
        .map_err(|_| format!("{label} must be an unsigned integer"))
}

fn build_pipeline(fixture: &Path) -> Result<CompositePipeline, String> {
    let policy = CompositePolicy {
        upstream_failures: UpstreamFailurePolicy::CollapseIntoInvalid,
        ..CompositePolicy::default()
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
        .map_err(display)?,
        RasterSchema::new(BANDS, DataType::U16).map_err(display)?,
        Reducer::last_valid(BANDS, DataType::U16, 0.0).map_err(display)?,
        policy,
        OutputProducts {
            scene_id: true,
            timestamp: true,
            scene_ordinal: true,
            selected_key: false,
            uncertainty: false,
        },
    )
    .map_err(display)?;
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
        TileShape::new(73, 61).map_err(display)?,
        TileShape::new(8, 8).map_err(display)?,
    )
    .map_err(display)?
    .with_allocator_slack_bytes(16 * 1024);
    let mut builder =
        CompositePipelineBuilder::new_with_schema(plan, schema, options).map_err(display)?;
    for scene in SCENES.into_iter().rev() {
        builder
            .add_scene(build_scene(fixture, scene)?)
            .map_err(display)?;
    }
    builder.seal().map_err(display)
}

fn build_scene(fixture: &Path, scene: SceneDefinition) -> Result<SceneRegistration, String> {
    let red = open_field(&fixture.join(format!(
        "scene_{}_{}_red_u16.tif",
        scene.ordinal, scene.date
    )))?;
    let nir = open_field(&fixture.join(format!(
        "scene_{}_{}_nir08_u16.tif",
        scene.ordinal, scene.date
    )))?;
    let qa = open_mapped_field(&fixture.join(format!(
        "scene_{}_{}_qa_pixel_u16.tif",
        scene.ordinal, scene.date
    )))?;
    let imagery = SceneImagerySource::ordered_fields(vec![red, nir]).map_err(display)?;
    let validity = SceneValiditySource::new(
        qa,
        SceneValidityRule::MaskedBitsClearAreValid {
            mask: QA_REJECT_MASK,
        },
    )
    .map_err(display)?;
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
        .map_err(display)?,
    ));
    Ok(SceneRegistration {
        id: SceneId::new(scene.scene_id),
        ordinal: SceneOrdinal::new(scene.ordinal),
        acquisition_time: Some(SceneTimestamp::from_unix_nanoseconds(scene.timestamp_ns)),
        source,
        geometry,
        footprint: PixelBounds::new(0, 0, WIDTH, HEIGHT).map_err(display)?,
        footprint_precision: FootprintPrecision::ExactRectangle,
    })
}

fn open_field(path: &Path) -> Result<SceneRasterFieldSource, String> {
    open_field_with_mapping(path, false)
}

fn open_mapped_field(path: &Path) -> Result<SceneRasterFieldSource, String> {
    open_field_with_mapping(path, true)
}

fn open_field_with_mapping(path: &Path, mapped: bool) -> Result<SceneRasterFieldSource, String> {
    let source = Arc::new(RasterSource::open(path).map_err(display)?);
    let image = source
        .info()
        .images
        .first()
        .ok_or_else(|| format!("{} has no TIFF images", path.display()))?;
    if (
        image.width,
        image.height,
        image.bands,
        image.dtype,
        image.compression,
    ) != (256, 256, 1, Some(DataType::U16), 1)
    {
        return Err(format!(
            "{} has an unexpected source schema",
            path.display()
        ));
    }
    if mapped {
        SceneRasterFieldSource::native_tiff_mapped(source, 0, Interpolation::Nearest)
            .map_err(display)
    } else {
        SceneRasterFieldSource::native_tiff(source, 0).map_err(display)
    }
}

fn verify_static_contract(pipeline: &CompositePipeline) -> Result<(), String> {
    let order = pipeline
        .registry()
        .scenes()
        .iter()
        .map(|scene| (scene.ordinal().get(), scene.id().get()))
        .collect::<Vec<_>>();
    let expected = SCENES
        .iter()
        .map(|scene| (scene.ordinal, scene.scene_id))
        .collect::<Vec<_>>();
    if order != expected {
        return Err("sealed scene order differs from the fixture contract".into());
    }
    let capabilities = pipeline.capabilities();
    if !capabilities.exact_native_roi_reads
        || !capabilities.affine_host
        || !capabilities.affine_candidate_scalar_sources
        || capabilities.runtime_fallback
        || capabilities.gpu
        || capabilities.gds
        || pipeline.schedule().peak_live_bytes > ACTIVE_PAYLOAD_BUDGET
    {
        return Err("sealed pipeline capabilities or active-payload admission changed".into());
    }
    let explanation = pipeline.explain_json().to_ascii_lowercase();
    if !explanation.contains("\"scene_cube\":false")
        || !explanation.contains("\"fallback\":false")
        || explanation.contains("gdal")
    {
        return Err("pipeline explanation does not prove the no-cube/no-fallback boundary".into());
    }
    Ok(())
}

fn run_once(pipeline: &CompositePipeline) -> Result<Run, String> {
    let started = Instant::now();
    let mut values = vec![u16::MAX; PIXELS * BANDS];
    let mut validity = vec![0_u8; PIXELS.div_ceil(8)];
    let mut status = vec![u8::MAX; PIXELS];
    let mut count = vec![u64::MAX; PIXELS];
    let mut scene_id = vec![0_u64; PIXELS];
    let mut timestamp = vec![0_i64; PIXELS];
    let mut scene_ordinal = vec![0_u64; PIXELS];
    let mut stages = StageNanoseconds::default();
    let mut receipt = StructuralReceipt {
        tiles: pipeline.schedule().tiles.len(),
        scene_submissions: 0,
        imagery_reads: 0,
        validity_reads: 0,
        selected_file_bytes: 0,
        decoded_bytes: 0,
        order_hash: 0,
        planned_peak_live_bytes: 0,
        valid_pixels: 0,
        no_observation_pixels: 0,
    };
    let mut order_hash = None;
    for tile_index in 0..pipeline.schedule().tiles.len() {
        let region = pipeline.schedule().tiles[tile_index].region;
        let pixels = region.width * region.height;
        let mut tile_values = vec![-1.0_f64; pixels * BANDS];
        let mut tile_validity = vec![0_u8; pixels.div_ceil(8)];
        let mut tile_status = vec![CompositePixelStatus::NumericalFailure; pixels];
        let mut tile_count = vec![u64::MAX; pixels];
        let mut tile_scene_id = vec![0_u64; pixels];
        let mut tile_timestamp = vec![0_i64; pixels];
        let mut tile_scene_ordinal = vec![0_u64; pixels];
        let outcome = {
            let mut output = CompositeOutputMut::new_with_composite_status(
                &mut tile_values,
                &mut tile_validity,
                &mut tile_status,
                &mut tile_count,
            );
            output.scene_id = Some(&mut tile_scene_id);
            output.timestamp = Some(&mut tile_timestamp);
            output.scene_ordinal = Some(&mut tile_scene_ordinal);
            pipeline
                .execute_host_tile_at(tile_index, &mut output, None)
                .map_err(display)?
        };
        let tile_receipt = match outcome {
            PipelineHostOutcome::Completed(receipt) => receipt,
            PipelineHostOutcome::Cancelled(_) => {
                return Err("uncancelled execution cancelled".into())
            }
        };
        if tile_receipt.backpressure.maximum_in_flight_candidates != 1
            || tile_receipt.fallback_used
            || tile_receipt.spill_used
            || tile_receipt.gpu_used
            || tile_receipt.gds_used
            || tile_receipt.memory.planned_peak_live_bytes > ACTIVE_PAYLOAD_BUDGET
        {
            return Err("runtime receipt violates the bounded native-host contract".into());
        }
        stages.add(tile_receipt.stages);
        receipt.scene_submissions += tile_receipt.backpressure.submission_boundaries;
        receipt.imagery_reads += tile_receipt.candidate_fields.imagery_reads;
        receipt.validity_reads += tile_receipt.candidate_fields.validity_reads;
        receipt.selected_file_bytes += tile_receipt.source_windows.selected_file_bytes;
        receipt.decoded_bytes += tile_receipt.source_windows.decoded_bytes;
        receipt.planned_peak_live_bytes = receipt
            .planned_peak_live_bytes
            .max(tile_receipt.memory.planned_peak_live_bytes);
        let composite = tile_receipt
            .composite
            .as_ref()
            .ok_or_else(|| "completed tile has no composite receipt".to_string())?;
        receipt.valid_pixels += composite.output_valid_pixels;
        receipt.no_observation_pixels += composite.output_no_observations;
        match order_hash {
            Some(expected) if expected != tile_receipt.candidate_order_hash => {
                return Err("candidate order hash changed between tiles".into())
            }
            None => order_hash = Some(tile_receipt.candidate_order_hash),
            _ => {}
        }
        for row in 0..region.height {
            for column in 0..region.width {
                let local = row * region.width + column;
                let global = (region.y + row) * WIDTH + region.x + column;
                for band in 0..BANDS {
                    let value = tile_values[local * BANDS + band];
                    if value != value as u16 as f64 {
                        return Err(format!("non-native output value at pixel {global}"));
                    }
                    values[global * BANDS + band] = value as u16;
                }
                if tile_validity[local / 8] & (1 << (local % 8)) != 0 {
                    validity[global / 8] |= 1 << (global % 8);
                }
                status[global] = tile_status[local] as u8;
                count[global] = tile_count[local];
                scene_id[global] = tile_scene_id[local];
                timestamp[global] = tile_timestamp[local];
                scene_ordinal[global] = tile_scene_ordinal[local];
            }
        }
    }
    receipt.order_hash = order_hash.ok_or_else(|| "empty tile schedule".to_string())?;
    let complete_wall_nanoseconds = started.elapsed().as_nanos();
    Ok(Run {
        complete_wall_nanoseconds,
        stages,
        snapshot: Snapshot {
            values: hash_u16(&values),
            validity: hash_bytes(&validity),
            status: hash_bytes(&status),
            count: hash_u64(&count),
            scene_id: hash_u64(&scene_id),
            timestamp: hash_i64(&timestamp),
            scene_ordinal: hash_u64(&scene_ordinal),
        },
        receipt,
    })
}

fn verify_rerun(expected: &Run, actual: &Run) -> Result<(), String> {
    if actual.snapshot != expected.snapshot || actual.receipt != expected.receipt {
        return Err("deterministic rerun changed output hashes or structural receipt".into());
    }
    Ok(())
}

fn load_oracle(fixture: &Path) -> Result<Snapshot, String> {
    let values = read_u16_tiff(&fixture.join("oracle_last_valid_values_u16.tif"), BANDS)?;
    let status = read_u8_tiff(&fixture.join("oracle_status_u8.tif"), 1)?;
    let count_u16 = read_u16_tiff(&fixture.join("oracle_valid_count_u16.tif"), 1)?;
    let ordinal_u16 = read_u16_tiff(&fixture.join("oracle_last_valid_provenance_u16.tif"), 1)?;
    let mut validity = vec![0_u8; PIXELS.div_ceil(8)];
    let count = count_u16.iter().copied().map(u64::from).collect::<Vec<_>>();
    let mut scene_id = vec![u64::MAX; PIXELS];
    let mut timestamp = vec![i64::MIN; PIXELS];
    let mut scene_ordinal = vec![u64::MAX; PIXELS];
    for pixel in 0..PIXELS {
        let valid = status[pixel] == CompositePixelStatus::Valid as u8;
        if valid {
            validity[pixel / 8] |= 1 << (pixel % 8);
            let ordinal = usize::from(ordinal_u16[pixel]);
            let scene = SCENES
                .get(ordinal)
                .ok_or_else(|| format!("oracle has unknown ordinal {ordinal}"))?;
            scene_id[pixel] = scene.scene_id;
            timestamp[pixel] = scene.timestamp_ns;
            scene_ordinal[pixel] = scene.ordinal;
        } else if ordinal_u16[pixel] != u16::MAX || count[pixel] != 0 {
            return Err(format!("oracle products disagree at pixel {pixel}"));
        }
    }
    Ok(Snapshot {
        values: hash_u16(&values),
        validity: hash_bytes(&validity),
        status: hash_bytes(&status),
        count: hash_u64(&count),
        scene_id: hash_u64(&scene_id),
        timestamp: hash_i64(&timestamp),
        scene_ordinal: hash_u64(&scene_ordinal),
    })
}

fn verify_oracle(oracle: &Snapshot, actual: &Snapshot) -> Result<(), String> {
    if oracle != actual {
        return Err(format!(
            "last-valid output hashes differ from oracle: expected {}, got {}",
            oracle.json(),
            actual.json()
        ));
    }
    Ok(())
}

fn read_u16_tiff(path: &Path, bands: usize) -> Result<Vec<u16>, String> {
    let source = RasterSource::open(path).map_err(display)?;
    let image = source
        .info()
        .images
        .first()
        .ok_or_else(|| format!("{} has no TIFF images", path.display()))?;
    if (image.width, image.height, image.bands, image.dtype)
        != (WIDTH, HEIGHT, bands, Some(DataType::U16))
    {
        return Err(format!(
            "{} has an unexpected oracle schema",
            path.display()
        ));
    }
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
        .map_err(display)?
    };
    source
        .read_host(0, [0, 0, WIDTH, HEIGHT], &mut raster)
        .map_err(display)?;
    Ok(values)
}

fn read_u8_tiff(path: &Path, bands: usize) -> Result<Vec<u8>, String> {
    let source = RasterSource::open(path).map_err(display)?;
    let image = source
        .info()
        .images
        .first()
        .ok_or_else(|| format!("{} has no TIFF images", path.display()))?;
    if (image.width, image.height, image.bands, image.dtype)
        != (WIDTH, HEIGHT, bands, Some(DataType::U8))
    {
        return Err(format!(
            "{} has an unexpected oracle schema",
            path.display()
        ));
    }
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
        .map_err(display)?
    };
    source
        .read_host(0, [0, 0, WIDTH, HEIGHT], &mut raster)
        .map_err(display)?;
    Ok(values)
}

fn fixture_identity(fixture: &Path) -> Result<String, String> {
    let verification = Command::new("sha256sum")
        .args(["-c", "SHA256SUMS"])
        .current_dir(fixture)
        .output()
        .map_err(|error| format!("run sha256sum: {error}"))?;
    if !verification.status.success() {
        return Err(format!(
            "fixture SHA-256 verification failed: {}",
            String::from_utf8_lossy(&verification.stderr)
        ));
    }
    let checksum_manifest_hash = sha256(&fixture.join("SHA256SUMS"))?;
    let entries = parse_sha256sums(
        &fs::read_to_string(fixture.join("SHA256SUMS"))
            .map_err(|error| format!("read fixture SHA256SUMS: {error}"))?,
    )?;
    let mut scenes = String::new();
    for (index, scene) in SCENES.iter().enumerate() {
        if index != 0 {
            scenes.push(',');
        }
        let red = format!("scene_{}_{}_red_u16.tif", scene.ordinal, scene.date);
        let nir = format!("scene_{}_{}_nir08_u16.tif", scene.ordinal, scene.date);
        let qa = format!("scene_{}_{}_qa_pixel_u16.tif", scene.ordinal, scene.date);
        write!(
            scenes,
            concat!(
                "{{\"ordinal\":{},\"scene_id\":{},",
                "\"red_sha256\":\"{}\",\"nir08_sha256\":\"{}\",",
                "\"qa_pixel_sha256\":\"{}\"}}"
            ),
            scene.ordinal,
            scene.scene_id,
            checksum(&entries, &red)?,
            checksum(&entries, &nir)?,
            checksum(&entries, &qa)?,
        )
        .map_err(display)?;
    }
    Ok(format!(
        concat!(
            "{{\"kind\":\"real Landsat 8 Collection 2 Level-2 retained crops\",",
            "\"source_notice\":\"USGS/NASA Landsat Program\",",
            "\"sha256_verified\":true,\"sha256sums_sha256\":\"{}\",",
            "\"source_scenes\":[{}],",
            "\"oracle_values_sha256\":\"{}\",\"oracle_status_sha256\":\"{}\",",
            "\"oracle_count_sha256\":\"{}\",\"oracle_provenance_sha256\":\"{}\"}}"
        ),
        checksum_manifest_hash,
        scenes,
        checksum(&entries, "oracle_last_valid_values_u16.tif")?,
        checksum(&entries, "oracle_status_u8.tif")?,
        checksum(&entries, "oracle_valid_count_u16.tif")?,
        checksum(&entries, "oracle_last_valid_provenance_u16.tif")?,
    ))
}

fn parse_sha256sums(contents: &str) -> Result<BTreeMap<String, String>, String> {
    let mut entries = BTreeMap::new();
    for line in contents.lines() {
        let (hash, name) = line
            .split_once("  ")
            .ok_or_else(|| format!("invalid SHA256SUMS line: {line}"))?;
        if hash.len() != 64 || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(format!("invalid SHA-256 in SHA256SUMS: {hash}"));
        }
        entries.insert(name.to_string(), hash.to_ascii_lowercase());
    }
    Ok(entries)
}

fn checksum<'a>(entries: &'a BTreeMap<String, String>, name: &str) -> Result<&'a str, String> {
    entries
        .get(name)
        .map(String::as_str)
        .ok_or_else(|| format!("SHA256SUMS has no {name}"))
}

fn sha256(path: &Path) -> Result<String, String> {
    let output = Command::new("sha256sum")
        .arg(path)
        .output()
        .map_err(|error| format!("hash {}: {error}", path.display()))?;
    if !output.status.success() {
        return Err(format!("sha256sum failed for {}", path.display()));
    }
    String::from_utf8(output.stdout)
        .map_err(display)?
        .split_whitespace()
        .next()
        .map(str::to_owned)
        .ok_or_else(|| format!("sha256sum returned no hash for {}", path.display()))
}

fn structural_receipt_json(receipt: &StructuralReceipt) -> String {
    format!(
        concat!(
            "{{\"tiles\":{},\"scene_submissions\":{},\"imagery_file_reads\":{},",
            "\"validity_file_reads\":{},\"selected_file_bytes\":{},",
            "\"decoded_bytes\":{},\"candidate_order_hash\":\"{:016x}\",",
            "\"planned_peak_active_payload_bytes\":{},\"valid_pixels\":{},",
            "\"no_observation_pixels\":{}}}"
        ),
        receipt.tiles,
        receipt.scene_submissions,
        receipt.imagery_reads,
        receipt.validity_reads,
        receipt.selected_file_bytes,
        receipt.decoded_bytes,
        receipt.order_hash,
        receipt.planned_peak_live_bytes,
        receipt.valid_pixels,
        receipt.no_observation_pixels,
    )
}

fn summary(values: &[u128]) -> String {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    format!(
        "{{\"minimum\":{},\"median\":{},\"maximum\":{}}}",
        sorted[0],
        sorted[sorted.len() / 2],
        sorted[sorted.len() - 1]
    )
}

fn stage_summary(runs: &[Run]) -> String {
    type StageField = (&'static str, fn(&Run) -> u128);
    let fields: [StageField; 7] = [
        ("planning", |run| run.stages.planning),
        ("storage_read", |run| run.stages.storage_read),
        ("geometry_map", |run| run.stages.geometry),
        ("native_to_accumulator_conversion", |run| {
            run.stages.conversion
        }),
        ("accumulate", |run| run.stages.accumulate),
        ("replay_transition", |run| run.stages.replay_transition),
        ("finalize", |run| run.stages.finalize),
    ];
    let mut document = String::from("{");
    for (index, (name, value)) in fields.iter().enumerate() {
        if index != 0 {
            document.push(',');
        }
        write!(
            document,
            "\"{name}\":{}",
            summary(&runs.iter().map(value).collect::<Vec<_>>())
        )
        .expect("write to string");
    }
    document.push('}');
    document
}

fn process_hwm_bytes() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    line.split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

fn hash_bytes(values: &[u8]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x1000_0000_01b3)
    })
}

fn hash_u16(values: &[u16]) -> u64 {
    hash_bytes(
        &values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn hash_u64(values: &[u64]) -> u64 {
    hash_bytes(
        &values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn hash_i64(values: &[i64]) -> u64 {
    hash_bytes(
        &values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn display(error: impl std::fmt::Display) -> String {
    error.to_string()
}
