// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::{
    AccumulationPrecision, CandidateStatus, CompositeCandidate, CompositeOutputMut, CompositePlan,
    CompositePolicy, CompositeReceipt, CompositeTile, DataType, GridSchema, Interpolation,
    OrthorectifyGrid, OrthorectifyOptions, OrthorectifyPlan, OrthorectifyReceipt, OrthorectifyTile,
    OutputPrecision, OutputProducts, PixelStatus, Provenance, QuantileSpec, Raster, RasterMut,
    RasterSchema, Reducer, ReducerSpec, ReducerStatus, RpcModel, SensorModelHandle,
    TerrainDataType, TerrainGrid, TerrainOptions, TerrainPlan, TerrainUnit,
    TerrainVerticalReference, TerrainView, WarpOptions, GEOTIFF_RPC_VALUE_COUNT,
};
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::mem::{size_of, size_of_val};
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::sync::Arc;
use std::time::Instant;

const SCHEMA_VERSION: u32 = 1;
const FIXTURE_SEED: u64 = 0x4355_5241_5354_4552;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Host,
    Gpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Workload {
    All,
    Orthorectify,
    CompositeFirst,
    CompositeMean,
    CompositeQuantile,
}

struct Arguments {
    backend: Backend,
    workload: Workload,
    width: usize,
    height: usize,
    bands: usize,
    scenes: usize,
    warmup: usize,
    iterations: usize,
}

#[derive(Clone, Default)]
struct RunTiming {
    stages: BTreeMap<&'static str, u128>,
}

impl RunTiming {
    fn set(&mut self, name: &'static str, nanoseconds: u128) {
        self.stages.insert(name, nanoseconds);
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Snapshot {
    pixels: u64,
    validity: u64,
    status: u64,
    count: Option<u64>,
    scene_id: Option<u64>,
    timestamp: Option<u64>,
    scene_ordinal: Option<u64>,
}

impl Snapshot {
    fn json(&self) -> String {
        format!(
            concat!(
                "{{\"algorithm\":\"fnv1a64-le-v1\",\"pixels\":\"{:016x}\",",
                "\"validity\":\"{:016x}\",\"status\":\"{:016x}\",",
                "\"count\":{},\"scene_id\":{},\"timestamp\":{},",
                "\"scene_ordinal\":{}}}"
            ),
            self.pixels,
            self.validity,
            self.status,
            optional_hash(self.count),
            optional_hash(self.scene_id),
            optional_hash(self.timestamp),
            optional_hash(self.scene_ordinal),
        )
    }
}

fn main() {
    let arguments = parse_arguments();
    if arguments.backend == Backend::Gpu {
        println!("{}", unsupported_gpu_report(&arguments));
        process::exit(3);
    }

    let started_rss = resident_bytes();
    let mut reports = Vec::new();
    let mut run = |workload| match workload {
        Workload::Orthorectify => {
            reports.push(qualify_orthorectification(&arguments).unwrap_or_else(fatal_workload))
        }
        Workload::CompositeFirst => reports.push(
            qualify_composite(&arguments, CompositeKind::FirstValid).unwrap_or_else(fatal_workload),
        ),
        Workload::CompositeMean => reports.push(
            qualify_composite(&arguments, CompositeKind::Mean).unwrap_or_else(fatal_workload),
        ),
        Workload::CompositeQuantile => reports.push(
            qualify_composite(&arguments, CompositeKind::ExactQuantile)
                .unwrap_or_else(fatal_workload),
        ),
        Workload::All => unreachable!(),
    };
    match arguments.workload {
        Workload::All => {
            run(Workload::Orthorectify);
            run(Workload::CompositeFirst);
            run(Workload::CompositeMean);
            run(Workload::CompositeQuantile);
        }
        workload => run(workload),
    }

    let identity = identity_packet();
    let workloads = reports.join(",");
    println!(
        concat!(
            "{{\"schema_version\":{},\"role\":\"cugeo-raster-library-qualification\",",
            "\"run_status\":\"passed\",\"backend\":\"host\",",
            "\"identity\":{},\"protocol\":{{\"warmup_iterations\":{},",
            "\"measured_iterations\":{},\"cache_policy\":",
            "\"generated-memory-resident\",\"power_clock_state\":\"uncontrolled\",",
            "\"host_peak_rss_scope\":\"whole-process-high-water-mark\",",
            "\"rss_before_workloads_bytes\":{},\"rss_after_workloads_bytes\":{}}},",
            "\"workloads\":[{}]}}"
        ),
        SCHEMA_VERSION,
        identity,
        arguments.warmup,
        arguments.iterations,
        optional_u64(started_rss),
        optional_u64(resident_bytes()),
        workloads,
    );
}

fn fatal_workload(error: String) -> String {
    eprintln!("qualification failed: {error}");
    process::exit(1);
}

fn parse_arguments() -> Arguments {
    let mut result = Arguments {
        backend: Backend::Host,
        workload: Workload::All,
        width: 256,
        height: 256,
        bands: 3,
        scenes: 8,
        warmup: 1,
        iterations: 5,
    };
    let mut values = env::args().skip(1);
    while let Some(argument) = values.next() {
        match argument.as_str() {
            "--backend" => {
                result.backend = match required_value(&mut values, "--backend").as_str() {
                    "host" => Backend::Host,
                    "gpu" => Backend::Gpu,
                    _ => usage("--backend must be host or gpu"),
                }
            }
            "--workload" => {
                result.workload = match required_value(&mut values, "--workload").as_str() {
                    "all" => Workload::All,
                    "orthorectify" => Workload::Orthorectify,
                    "composite-first-valid" => Workload::CompositeFirst,
                    "composite-mean" => Workload::CompositeMean,
                    "composite-exact-quantile" => Workload::CompositeQuantile,
                    _ => usage("unknown --workload"),
                }
            }
            "--width" => result.width = positive(&required_value(&mut values, "--width")),
            "--height" => result.height = positive(&required_value(&mut values, "--height")),
            "--bands" => result.bands = positive(&required_value(&mut values, "--bands")),
            "--scenes" => result.scenes = positive(&required_value(&mut values, "--scenes")),
            "--warmup" => result.warmup = nonnegative(&required_value(&mut values, "--warmup")),
            "--iterations" => {
                result.iterations = positive(&required_value(&mut values, "--iterations"))
            }
            "--help" | "-h" => usage(""),
            _ => usage(&format!("unknown argument {argument}")),
        }
    }
    result
}

fn required_value(values: &mut impl Iterator<Item = String>, option: &str) -> String {
    values
        .next()
        .unwrap_or_else(|| usage(&format!("{option} needs a value")))
}

fn positive(value: &str) -> usize {
    let parsed = nonnegative(value);
    if parsed == 0 {
        usage("numeric value must be positive");
    }
    parsed
}

fn nonnegative(value: &str) -> usize {
    value
        .parse::<usize>()
        .unwrap_or_else(|_| usage("numeric value must be a nonnegative integer"))
}

fn usage(problem: &str) -> ! {
    if !problem.is_empty() {
        eprintln!("{problem}\n");
    }
    eprintln!(
        "usage: cugeo-raster-qualification [--backend host|gpu] \\\n+         [--workload all|orthorectify|composite-first-valid|composite-mean|composite-exact-quantile] \\\n+         [--width N] [--height N] [--bands N] [--scenes N] \\\n+         [--warmup N] [--iterations N]"
    );
    process::exit(if problem.is_empty() { 0 } else { 2 });
}

fn qualify_orthorectification(arguments: &Arguments) -> Result<String, String> {
    let width = arguments.width;
    let height = arguments.height;
    let bands = arguments.bands;
    let pixels = width.checked_mul(height).ok_or("pixel count overflow")?;
    let values = pixels.checked_mul(bands).ok_or("value count overflow")?;

    let fixture_started = Instant::now();
    let source: Vec<u16> = (0..values)
        .map(|index| ((index as u64 * 17 + FIXTURE_SEED) % 65_521) as u16)
        .collect();
    let terrain = vec![0.0_f64; pixels];
    let fixture_generation_ns = fixture_started.elapsed().as_nanos();
    let fixture_hash = hash_pair(hash_u16(&source), hash_f64(&terrain));

    let plan_started = Instant::now();
    let plan = make_ortho_plan(width, height, bands)?;
    let plan_create_ns = plan_started.elapsed().as_nanos();
    let tile = OrthorectifyTile::new(0, 0, width, height).map_err(display)?;
    let layout = plan.geometry_host_scratch_layout(tile).map_err(display)?;
    let mut scratch_words = vec![0_u64; layout.bytes.div_ceil(size_of::<u64>())];
    let scratch = bytes_mut(&mut scratch_words, layout.bytes);
    let mut destination = vec![0_u16; values];
    let mut validity = vec![0_u8; pixels.div_ceil(8)];
    let mut status = vec![PixelStatus::SensorFailure; pixels];
    let source_view = unsafe { raster_u16(&source, width, height, bands)? };
    let terrain_view = unsafe { terrain_f64(&terrain, width, height)? };

    let (cold_timing, cold_snapshot, cold_receipt) = run_ortho_once(
        &plan,
        tile,
        terrain_view,
        source_view,
        scratch,
        &mut destination,
        &mut validity,
        &mut status,
    )?;
    verify_ortho_reference(&source, &destination, &validity, &status)?;
    for _ in 0..arguments.warmup {
        let (_, snapshot, _) = run_ortho_once(
            &plan,
            tile,
            terrain_view,
            source_view,
            scratch,
            &mut destination,
            &mut validity,
            &mut status,
        )?;
        if snapshot != cold_snapshot {
            return Err("orthorectification warmup output changed".into());
        }
    }
    let mut warm_timings = Vec::with_capacity(arguments.iterations);
    for _ in 0..arguments.iterations {
        let (timing, snapshot, _) = run_ortho_once(
            &plan,
            tile,
            terrain_view,
            source_view,
            scratch,
            &mut destination,
            &mut validity,
            &mut status,
        )?;
        if snapshot != cold_snapshot {
            return Err("orthorectification measured output changed".into());
        }
        warm_timings.push(timing);
    }

    let caller_live = source.len() * size_of::<u16>()
        + terrain.len() * size_of::<f64>()
        + layout.bytes
        + destination.len() * size_of::<u16>()
        + validity.len()
        + status.len() * size_of::<PixelStatus>();
    Ok(format!(
        concat!(
            "{{\"name\":\"orthorectify-rpc00b-dem-nearest\",",
            "\"operation\":\"orthorectification\",\"backend\":\"host\",",
            "\"semantic_identity\":{{\"sensor\":\"rpc00b\",",
            "\"terrain\":\"raster-f64-wgs84-ellipsoid-metres\",",
            "\"destination_epsg\":4326,\"grid_convention\":\"pixel-corner\",",
            "\"image_interpolation\":\"nearest\",\"terrain_interpolation\":\"nearest\",",
            "\"dtype\":\"UInt16\",\"bands\":{},\"shape\":[{},{},{}],",
            "\"source_nodata\":null,\"output_fill\":0,",
            "\"timing_boundary\":\"caller-resident DEM/source through geometry and sampling; excludes fixture generation and plan construction\"}},",
            "\"fixture\":{{\"kind\":\"generated\",\"recipe\":",
            "\"source[index]=(17*index+seed)%65521; flat zero-height DEM\",",
            "\"seed\":\"0x{:016x}\",\"input_hash\":\"{:016x}\",",
            "\"hash_algorithm\":\"fnv1a64-le-v1\",",
            "\"generation_nanoseconds\":{}}},",
            "\"cold\":{{\"plan_create_nanoseconds\":{},\"execution\":{}}},",
            "\"warm\":{},\"correctness\":{{\"status\":\"passed\",",
            "\"reference\":\"independent identity mapping v1\",\"hashes\":{},",
            "\"status_counts\":{}}},",
            "\"receipt\":{},",
            "\"memory\":{{\"known_caller_peak_live_bytes\":{},",
            "\"source_bytes\":{},\"terrain_bytes\":{},\"geometry_scratch_bytes\":{},",
            "\"destination_bytes\":{},\"validity_bytes\":{},\"status_bytes\":{},",
            "\"internal_plan_bytes_exposed\":false,\"allocation_policy\":",
            "\"all pixel-dependent storage allocated once outside timed execution\"}}}}"
        ),
        bands,
        height,
        width,
        bands,
        FIXTURE_SEED,
        fixture_hash,
        fixture_generation_ns,
        plan_create_ns,
        timing_json(&cold_timing),
        timing_summary_json(&warm_timings),
        cold_snapshot.json(),
        ortho_status_counts_json(&status),
        ortho_receipt_json(&cold_receipt),
        caller_live,
        source.len() * size_of::<u16>(),
        terrain.len() * size_of::<f64>(),
        layout.bytes,
        destination.len() * size_of::<u16>(),
        validity.len(),
        status.len() * size_of::<PixelStatus>(),
    ))
}

fn make_ortho_plan(
    width: usize,
    height: usize,
    bands: usize,
) -> Result<Arc<OrthorectifyPlan>, String> {
    let mut rpc = [0.0; GEOTIFF_RPC_VALUE_COUNT];
    rpc[2] = -0.5;
    rpc[3] = -0.5;
    // Keep the generated geographic grid inside ordinary longitude/latitude
    // ranges at benchmark scales.  The power-of-two spacing and reciprocal
    // RPC image scales preserve an exact pixel-for-pixel identity mapping.
    rpc[7] = 1024.0;
    rpc[8] = 1024.0;
    rpc[9] = 1.0;
    rpc[10] = 1.0;
    rpc[11] = 1.0;
    rpc[14] = 1.0;
    rpc[32] = 1.0;
    rpc[53] = 1.0;
    rpc[72] = 1.0;
    let transform = [0.0, 1.0 / 1024.0, 0.0, 0.0, 0.0, 1.0 / 1024.0];
    let terrain = TerrainPlan::raster(
        TerrainGrid::new(width, height, transform, "EPSG:4326").map_err(display)?,
        TerrainOptions {
            interpolation: Interpolation::Nearest,
            dtype: TerrainDataType::F64,
            scale: 1.0,
            offset: 0.0,
            nodata: None,
            units: TerrainUnit::Metre,
            vertical_reference: TerrainVerticalReference::Wgs84Ellipsoid,
        },
    )
    .map_err(display)?;
    let options = OrthorectifyOptions::new(
        width,
        height,
        bands,
        DataType::U16,
        OrthorectifyGrid::new(width, height, transform, "EPSG:4326").map_err(display)?,
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 0.0,
        },
    )
    .map_err(display)?;
    Ok(Arc::new(
        OrthorectifyPlan::new(
            Arc::new(SensorModelHandle::rpc(
                RpcModel::from_geotiff_tag(&rpc).map_err(display)?,
            )),
            Arc::new(terrain),
            options,
        )
        .map_err(display)?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_ortho_once(
    plan: &Arc<OrthorectifyPlan>,
    tile: OrthorectifyTile,
    terrain: TerrainView<'_>,
    source: Raster<'_>,
    scratch: &mut [u8],
    destination: &mut [u16],
    validity: &mut [u8],
    status: &mut [PixelStatus],
) -> Result<(RunTiming, Snapshot, OrthorectifyReceipt), String> {
    let total = Instant::now();
    let geometry_started = Instant::now();
    let geometry = plan
        .geometry_host_into(terrain, tile, scratch)
        .map_err(display)?;
    let geometry_ns = geometry_started.elapsed().as_nanos();
    let sample_started = Instant::now();
    let destination_view =
        unsafe { raster_mut_u16(destination, tile.width, tile.height, plan.options().bands())? };
    let receipt = plan
        .sample_host_view(
            &geometry,
            Some(source),
            geometry.source_window().map(|window| (window.x, window.y)),
            destination_view,
            None,
            Some(validity),
            status,
        )
        .map_err(display)?;
    let sample_ns = sample_started.elapsed().as_nanos();
    let mut timing = RunTiming::default();
    timing.set("geometry", geometry_ns);
    timing.set("sample", sample_ns);
    timing.set("library_compute_total", total.elapsed().as_nanos());
    Ok((
        timing,
        Snapshot {
            pixels: hash_u16(destination),
            validity: hash_bytes(validity),
            status: hash_pixel_status(status),
            count: None,
            scene_id: None,
            timestamp: None,
            scene_ordinal: None,
        },
        receipt,
    ))
}

unsafe fn raster_u16(
    values: &[u16],
    width: usize,
    height: usize,
    bands: usize,
) -> Result<Raster<'_>, String> {
    let pixel_stride = bands.checked_mul(2).ok_or("pixel stride overflow")?;
    Raster::from_raw(
        values.as_ptr().cast(),
        values.len() * 2,
        width,
        height,
        bands,
        width
            .checked_mul(pixel_stride)
            .ok_or("row stride overflow")?,
        pixel_stride,
        2,
        DataType::U16,
    )
    .map_err(display)
}

unsafe fn raster_mut_u16(
    values: &mut [u16],
    width: usize,
    height: usize,
    bands: usize,
) -> Result<RasterMut<'_>, String> {
    let pixel_stride = bands.checked_mul(2).ok_or("pixel stride overflow")?;
    RasterMut::from_raw(
        values.as_mut_ptr().cast(),
        values.len() * 2,
        width,
        height,
        bands,
        width
            .checked_mul(pixel_stride)
            .ok_or("row stride overflow")?,
        pixel_stride,
        2,
        DataType::U16,
    )
    .map_err(display)
}

unsafe fn terrain_f64(
    values: &[f64],
    width: usize,
    height: usize,
) -> Result<TerrainView<'_>, String> {
    TerrainView::from_raw(
        values.as_ptr().cast(),
        size_of_val(values),
        width,
        height,
        width * size_of::<f64>(),
        size_of::<f64>(),
        TerrainDataType::F64,
        None,
    )
    .map_err(display)
}

fn verify_ortho_reference(
    source: &[u16],
    destination: &[u16],
    validity: &[u8],
    status: &[PixelStatus],
) -> Result<(), String> {
    if destination != source {
        return Err("orthorectification pixels differ from independent identity reference".into());
    }
    for pixel in 0..status.len() {
        if status[pixel] != PixelStatus::Valid || validity[pixel / 8] & (1 << (pixel % 8)) == 0 {
            return Err(format!(
                "orthorectification identity pixel {pixel} is invalid"
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum CompositeKind {
    FirstValid,
    Mean,
    ExactQuantile,
}

impl CompositeKind {
    fn name(self) -> &'static str {
        match self {
            Self::FirstValid => "composite-first-valid",
            Self::Mean => "composite-mean-checked-u64-native",
            Self::ExactQuantile => "composite-exact-quantile-lower-observed-rank",
        }
    }

    fn bands(self, requested: usize) -> usize {
        match self {
            Self::ExactQuantile => 1,
            _ => requested,
        }
    }

    fn semantic_json(self) -> &'static str {
        match self {
            Self::FirstValid => concat!(
                "{\"reducer\":\"first-valid\",\"tie_policy\":\"first accepted in strict scene ordinal order\",",
                "\"output_precision\":\"native UInt16 represented by host f64 API\"}"
            ),
            Self::Mean => concat!(
                "{\"reducer\":\"mean\",\"accumulation\":\"checked-u64\",",
                "\"output_precision\":\"native UInt16, round-ties-even\",\"variance\":null}"
            ),
            Self::ExactQuantile => concat!(
                "{\"reducer\":\"exact-quantile\",\"quantile\":0.5,",
                "\"rank\":\"floor(q*(n-1)) lower observed\",\"key_dtype\":\"UInt16\",",
                "\"output_precision\":\"native UInt16 represented by host f64 API\",",
                "\"selected_scene_provenance\":false}"
            ),
        }
    }
}

fn qualify_composite(arguments: &Arguments, kind: CompositeKind) -> Result<String, String> {
    let width = arguments.width;
    let height = arguments.height;
    let bands = kind.bands(arguments.bands);
    let pixels = width.checked_mul(height).ok_or("pixel count overflow")?;
    let value_count = pixels.checked_mul(bands).ok_or("value count overflow")?;

    let plan_started = Instant::now();
    let reducer = match kind {
        CompositeKind::FirstValid => Reducer::first_valid(bands, DataType::U16, 0.0),
        CompositeKind::Mean => Reducer::mean(
            bands,
            DataType::U16,
            0.0,
            AccumulationPrecision::CheckedU64,
            OutputPrecision::Native,
        ),
        CompositeKind::ExactQuantile => Reducer::new(
            1,
            DataType::U16,
            0.0,
            ReducerSpec::ExactQuantile(QuantileSpec {
                quantile: 0.5,
                key_dtype: DataType::U16,
                output: OutputPrecision::Native,
            }),
        ),
    }
    .map_err(display)?;
    let has_provenance = matches!(kind, CompositeKind::FirstValid);
    let products = OutputProducts {
        scene_id: has_provenance,
        timestamp: has_provenance,
        scene_ordinal: has_provenance,
        selected_key: false,
        uncertainty: false,
    };
    let plan = CompositePlan::new(
        GridSchema::new(
            width,
            height,
            bands,
            DataType::U16,
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            Some(4326),
        )
        .map_err(display)?,
        RasterSchema::new(bands, DataType::U16).map_err(display)?,
        reducer,
        CompositePolicy::default(),
        products,
    )
    .map_err(display)?;
    let plan_create_ns = plan_started.elapsed().as_nanos();
    let tile = CompositeTile::new(0, 0, width, height);
    let layout = plan.state_layout(tile).map_err(display)?;
    let mut workspace_words = vec![0_u64; layout.bytes.div_ceil(size_of::<u64>())];
    let workspace = bytes_mut(&mut workspace_words, layout.bytes);
    let mut candidate_values = vec![0.0_f64; value_count];
    let mut candidate_validity = vec![0_u8; pixels.div_ceil(8)];
    let mut candidate_status = vec![CandidateStatus::Valid; pixels];
    let mut output_values = vec![0.0_f64; value_count];
    let mut output_validity = vec![0_u8; pixels.div_ceil(8)];
    let mut output_status = vec![ReducerStatus::NoObservations; pixels];
    let mut output_count = vec![0_u64; pixels];
    let mut scene_id = has_provenance.then(|| vec![u64::MAX; pixels]);
    let mut timestamp = has_provenance.then(|| vec![i64::MIN; pixels]);
    let mut scene_ordinal = has_provenance.then(|| vec![u64::MAX; pixels]);

    let (cold_timing, cold_snapshot, cold_receipt, warm_timings) = {
        let mut buffers = CompositeBuffers {
            workspace,
            candidate_values: &mut candidate_values,
            candidate_validity: &mut candidate_validity,
            candidate_status: &mut candidate_status,
            output_values: &mut output_values,
            output_validity: &mut output_validity,
            output_status: &mut output_status,
            output_count: &mut output_count,
            scene_id: scene_id.as_deref_mut(),
            timestamp: timestamp.as_deref_mut(),
            scene_ordinal: scene_ordinal.as_deref_mut(),
        };
        let (cold_timing, cold_snapshot, cold_receipt) =
            run_composite_once(&plan, tile, arguments.scenes, &mut buffers)?;
        let reference = independent_composite_reference(kind, pixels, bands, arguments.scenes);
        verify_composite_reference(&buffers, &reference)?;
        for _ in 0..arguments.warmup {
            let (_, snapshot, _) = run_composite_once(&plan, tile, arguments.scenes, &mut buffers)?;
            if snapshot != cold_snapshot {
                return Err(format!("{} warmup output changed", kind.name()));
            }
        }
        let mut warm_timings = Vec::with_capacity(arguments.iterations);
        for _ in 0..arguments.iterations {
            let (timing, snapshot, _) =
                run_composite_once(&plan, tile, arguments.scenes, &mut buffers)?;
            if snapshot != cold_snapshot {
                return Err(format!("{} measured output changed", kind.name()));
            }
            warm_timings.push(timing);
        }
        (cold_timing, cold_snapshot, cold_receipt, warm_timings)
    };

    let output_product_bytes = scene_id.as_ref().map_or(0, |v| v.len() * 8)
        + timestamp.as_ref().map_or(0, |v| v.len() * 8)
        + scene_ordinal.as_ref().map_or(0, |v| v.len() * 8);
    let caller_live = layout.bytes
        + candidate_values.len() * 8
        + candidate_validity.len()
        + candidate_status.len() * size_of::<CandidateStatus>()
        + output_values.len() * 8
        + output_validity.len()
        + output_status.len() * size_of::<ReducerStatus>()
        + output_count.len() * 8
        + output_product_bytes;
    let fixture_hash = composite_fixture_hash(pixels, bands, arguments.scenes);
    Ok(format!(
        concat!(
            "{{\"name\":\"{}\",\"operation\":\"temporal-composite\",",
            "\"backend\":\"host\",\"semantic_identity\":{},",
            "\"grid\":{{\"shape\":[{},{},{}],\"epsg\":4326,",
            "\"grid_convention\":\"pixel-corner\"}},",
            "\"scene_protocol\":{{\"scenes\":{},\"order\":\"strictly-increasing-ordinal\",",
            "\"duplicates\":\"reject\",\"scene_cube\":false,\"passes\":{}}},",
            "\"fixture\":{{\"kind\":\"generated\",\"recipe\":",
            "\"one reusable aligned tile buffer; deterministic values, validity, and upstream status\",",
            "\"seed\":\"0x{:016x}\",\"input_hash\":\"{:016x}\",",
            "\"hash_algorithm\":\"fnv1a64-le-v1\"}},",
            "\"timing_boundary\":{{\"driver_total\":",
            "\"begin through finalize including deterministic candidate regeneration\",",
            "\"library_compute_total\":\"begin, accumulate, pass transition, and finalize only; excludes fixture regeneration\"}},",
            "\"cold\":{{\"plan_create_nanoseconds\":{},\"execution\":{}}},",
            "\"warm\":{},\"correctness\":{{\"status\":\"passed\",",
            "\"reference\":\"independent generated scalar reference v1\",",
            "\"hashes\":{},\"status_counts\":{}}},\"receipt\":{},",
            "\"memory\":{{\"known_caller_peak_live_bytes\":{},",
            "\"workspace_required_bytes\":{},\"single_candidate_values_bytes\":{},",
            "\"single_candidate_validity_bytes\":{},\"single_candidate_status_bytes\":{},",
            "\"output_core_bytes\":{},\"output_product_bytes\":{},",
            "\"internal_finalize_transient_bytes_exposed\":false,",
            "\"allocation_policy\":\"one caller workspace and one reusable candidate tile; no scene cube\"}}}}"
        ),
        kind.name(),
        kind.semantic_json(),
        height,
        width,
        bands,
        arguments.scenes,
        plan.reducer().pass_count(),
        FIXTURE_SEED,
        fixture_hash,
        plan_create_ns,
        timing_json(&cold_timing),
        timing_summary_json(&warm_timings),
        cold_snapshot.json(),
        reducer_status_counts_json(&output_status),
        composite_receipt_json(&cold_receipt),
        caller_live,
        layout.bytes,
        candidate_values.len() * 8,
        candidate_validity.len(),
        candidate_status.len() * size_of::<CandidateStatus>(),
        output_values.len() * 8
            + output_validity.len()
            + output_status.len() * size_of::<ReducerStatus>()
            + output_count.len() * 8,
        output_product_bytes,
    ))
}

struct CompositeBuffers<'a> {
    workspace: &'a mut [u8],
    candidate_values: &'a mut [f64],
    candidate_validity: &'a mut [u8],
    candidate_status: &'a mut [CandidateStatus],
    output_values: &'a mut [f64],
    output_validity: &'a mut [u8],
    output_status: &'a mut [ReducerStatus],
    output_count: &'a mut [u64],
    scene_id: Option<&'a mut [u64]>,
    timestamp: Option<&'a mut [i64]>,
    scene_ordinal: Option<&'a mut [u64]>,
}

fn run_composite_once(
    plan: &CompositePlan,
    tile: CompositeTile,
    scenes: usize,
    buffers: &mut CompositeBuffers<'_>,
) -> Result<(RunTiming, Snapshot, CompositeReceipt), String> {
    let driver_started = Instant::now();
    let begin_started = Instant::now();
    let mut session = plan
        .begin_host_in(tile, buffers.workspace)
        .map_err(display)?;
    let begin_ns = begin_started.elapsed().as_nanos();
    let passes = plan.reducer().pass_count();
    let mut generation_ns = 0_u128;
    let mut accumulate_ns = 0_u128;
    let mut transition_ns = 0_u128;
    for pass in 0..passes {
        for scene in 0..scenes {
            let generate_started = Instant::now();
            generate_candidate(
                scene,
                plan.candidate().bands,
                buffers.candidate_values,
                buffers.candidate_validity,
                buffers.candidate_status,
            );
            generation_ns += generate_started.elapsed().as_nanos();
            let candidate = CompositeCandidate::new(
                buffers.candidate_values,
                Provenance::new(
                    1_000 + scene as u64,
                    1_700_000_000 + scene as i64 * 86_400,
                    scene as u64,
                ),
            )
            .with_validity(buffers.candidate_validity)
            .with_status(buffers.candidate_status);
            let accumulate_started = Instant::now();
            session.accumulate(&candidate).map_err(display)?;
            accumulate_ns += accumulate_started.elapsed().as_nanos();
        }
        if pass + 1 < passes {
            let transition_started = Instant::now();
            session.next_pass().map_err(display)?;
            transition_ns += transition_started.elapsed().as_nanos();
        }
    }
    let finalize_started = Instant::now();
    let mut output = CompositeOutputMut::new(
        buffers.output_values,
        buffers.output_validity,
        buffers.output_status,
        buffers.output_count,
    );
    output.scene_id = buffers.scene_id.as_deref_mut();
    output.timestamp = buffers.timestamp.as_deref_mut();
    output.scene_ordinal = buffers.scene_ordinal.as_deref_mut();
    let receipt = session.finalize(&mut output).map_err(display)?;
    let finalize_ns = finalize_started.elapsed().as_nanos();

    let mut timing = RunTiming::default();
    timing.set("begin_session", begin_ns);
    timing.set("fixture_regeneration", generation_ns);
    timing.set("accumulate", accumulate_ns);
    timing.set("pass_transition", transition_ns);
    timing.set("finalize", finalize_ns);
    timing.set(
        "library_compute_total",
        begin_ns + accumulate_ns + transition_ns + finalize_ns,
    );
    timing.set("driver_total", driver_started.elapsed().as_nanos());
    let snapshot = Snapshot {
        pixels: hash_f64(buffers.output_values),
        validity: hash_bytes(buffers.output_validity),
        status: hash_reducer_status(buffers.output_status),
        count: Some(hash_u64(buffers.output_count)),
        scene_id: buffers.scene_id.as_deref().map(hash_u64),
        timestamp: buffers.timestamp.as_deref().map(hash_i64),
        scene_ordinal: buffers.scene_ordinal.as_deref().map(hash_u64),
    };
    Ok((timing, snapshot, receipt))
}

fn generate_candidate(
    scene: usize,
    bands: usize,
    values: &mut [f64],
    validity: &mut [u8],
    status: &mut [CandidateStatus],
) {
    validity.fill(0xff);
    for pixel in 0..status.len() {
        for band in 0..bands {
            values[pixel * bands + band] = generated_value(pixel, band, scene) as f64;
        }
        status[pixel] = generated_candidate_status(pixel, scene);
        if !generated_candidate_validity(pixel, scene) {
            validity[pixel / 8] &= !(1 << (pixel % 8));
        }
    }
}

fn generated_value(pixel: usize, band: usize, scene: usize) -> u16 {
    ((pixel as u64 * 17 + band as u64 * 97 + scene as u64 * 29 + FIXTURE_SEED) % 65_521) as u16
}

struct CompositeReference {
    values: Vec<f64>,
    validity: Vec<u8>,
    status: Vec<ReducerStatus>,
    count: Vec<u64>,
    scene_id: Option<Vec<u64>>,
    timestamp: Option<Vec<i64>>,
    scene_ordinal: Option<Vec<u64>>,
}

fn independent_composite_reference(
    kind: CompositeKind,
    pixels: usize,
    bands: usize,
    scenes: usize,
) -> CompositeReference {
    let mut values = vec![0.0; pixels * bands];
    let mut validity = vec![0_u8; pixels.div_ceil(8)];
    let mut status = vec![ReducerStatus::NoObservations; pixels];
    let mut count = vec![0_u64; pixels];
    let provenance = matches!(kind, CompositeKind::FirstValid);
    let mut scene_id = provenance.then(|| vec![u64::MAX; pixels]);
    let mut timestamp = provenance.then(|| vec![i64::MIN; pixels]);
    let mut scene_ordinal = provenance.then(|| vec![u64::MAX; pixels]);
    for pixel in 0..pixels {
        let accepted: Vec<usize> = (0..scenes)
            .filter(|scene| reference_candidate_valid(pixel, *scene))
            .collect();
        count[pixel] = accepted.len() as u64;
        if accepted.is_empty() {
            continue;
        }
        status[pixel] = ReducerStatus::Valid;
        validity[pixel / 8] |= 1 << (pixel % 8);
        match kind {
            CompositeKind::FirstValid => {
                let selected = accepted[0];
                for band in 0..bands {
                    values[pixel * bands + band] = generated_value(pixel, band, selected) as f64;
                }
                set_reference_provenance(
                    pixel,
                    selected,
                    &mut scene_id,
                    &mut timestamp,
                    &mut scene_ordinal,
                );
            }
            CompositeKind::Mean => {
                for band in 0..bands {
                    let sum: u64 = accepted
                        .iter()
                        .map(|scene| u64::from(generated_value(pixel, band, *scene)))
                        .sum();
                    values[pixel * bands + band] =
                        (sum as f64 / accepted.len() as f64).round_ties_even();
                }
            }
            CompositeKind::ExactQuantile => {
                let mut observations: Vec<(u16, usize)> = accepted
                    .iter()
                    .map(|scene| (generated_value(pixel, 0, *scene), *scene))
                    .collect();
                observations.sort_by_key(|observation| observation.0);
                let selected = observations[(observations.len() - 1) / 2];
                values[pixel] = selected.0 as f64;
            }
        }
    }
    CompositeReference {
        values,
        validity,
        status,
        count,
        scene_id,
        timestamp,
        scene_ordinal,
    }
}

fn reference_candidate_valid(pixel: usize, scene: usize) -> bool {
    generated_candidate_validity(pixel, scene)
        && generated_candidate_status(pixel, scene) == CandidateStatus::Valid
}

fn generated_candidate_validity(pixel: usize, scene: usize) -> bool {
    let selector = pixel.wrapping_add(scene.wrapping_mul(13));
    selector % 31 != 0
}

fn generated_candidate_status(pixel: usize, scene: usize) -> CandidateStatus {
    let selector = pixel.wrapping_add(scene.wrapping_mul(13));
    if selector % 113 == 0 {
        CandidateStatus::SourceFailure
    } else if selector % 47 == 0 {
        CandidateStatus::OutsideSource
    } else {
        CandidateStatus::Valid
    }
}

fn set_reference_provenance(
    pixel: usize,
    scene: usize,
    scene_id: &mut Option<Vec<u64>>,
    timestamp: &mut Option<Vec<i64>>,
    scene_ordinal: &mut Option<Vec<u64>>,
) {
    scene_id.as_mut().unwrap()[pixel] = 1_000 + scene as u64;
    timestamp.as_mut().unwrap()[pixel] = 1_700_000_000 + scene as i64 * 86_400;
    scene_ordinal.as_mut().unwrap()[pixel] = scene as u64;
}

fn verify_composite_reference(
    actual: &CompositeBuffers<'_>,
    expected: &CompositeReference,
) -> Result<(), String> {
    if actual.output_values != expected.values
        || actual.output_validity != expected.validity
        || actual.output_status != expected.status
        || actual.output_count != expected.count
        || actual.scene_id.as_deref() != expected.scene_id.as_deref()
        || actual.timestamp.as_deref() != expected.timestamp.as_deref()
        || actual.scene_ordinal.as_deref() != expected.scene_ordinal.as_deref()
    {
        return Err("composite output differs from independent generated reference".into());
    }
    Ok(())
}

fn composite_fixture_hash(pixels: usize, bands: usize, scenes: usize) -> u64 {
    let mut hash = Fnv1a::new();
    for scene in 0..scenes {
        hash.add(&(1_000 + scene as u64).to_le_bytes());
        hash.add(&(1_700_000_000 + scene as i64 * 86_400).to_le_bytes());
        hash.add(&(scene as u64).to_le_bytes());
        for pixel in 0..pixels {
            hash.add(&[generated_candidate_validity(pixel, scene) as u8]);
            hash.add(&[generated_candidate_status(pixel, scene) as u8]);
            for band in 0..bands {
                hash.add(&generated_value(pixel, band, scene).to_le_bytes());
            }
        }
    }
    hash.finish()
}

fn timing_json(timing: &RunTiming) -> String {
    let mut output = String::from("{");
    for (index, (name, value)) in timing.stages.iter().enumerate() {
        if index != 0 {
            output.push(',');
        }
        write!(output, "\"{name}_nanoseconds\":{value}").unwrap();
    }
    output.push('}');
    output
}

fn timing_summary_json(timings: &[RunTiming]) -> String {
    let mut output = format!("{{\"iterations\":{},\"stages\":{{", timings.len());
    let Some(first) = timings.first() else {
        output.push_str("}}");
        return output;
    };
    for (stage_index, name) in first.stages.keys().enumerate() {
        if stage_index != 0 {
            output.push(',');
        }
        let mut values: Vec<u128> = timings.iter().map(|timing| timing.stages[name]).collect();
        values.sort_unstable();
        let median = if values.len() % 2 == 0 {
            (values[values.len() / 2 - 1] + values[values.len() / 2]) / 2
        } else {
            values[values.len() / 2]
        };
        let samples = values
            .iter()
            .map(u128::to_string)
            .collect::<Vec<_>>()
            .join(",");
        write!(
            output,
            "\"{name}\":{{\"nanoseconds\":[{samples}],\"median_nanoseconds\":{median},\"minimum_nanoseconds\":{},\"maximum_nanoseconds\":{}}}",
            values[0],
            values[values.len() - 1],
        )
        .unwrap();
    }
    output.push_str("}}");
    output
}

fn ortho_status_counts_json(status: &[PixelStatus]) -> String {
    let mut counts = [0_u64; 6];
    for value in status {
        counts[*value as usize] += 1;
    }
    format!(
        "{{\"valid\":{},\"outside_source\":{},\"source_nodata\":{},\"coordinate_failure\":{},\"terrain_failure\":{},\"sensor_failure\":{}}}",
        counts[0], counts[1], counts[2], counts[3], counts[4], counts[5]
    )
}

fn reducer_status_counts_json(status: &[ReducerStatus]) -> String {
    let mut counts = [0_u64; 3];
    for value in status {
        counts[*value as usize] += 1;
    }
    format!(
        "{{\"valid\":{},\"no_observations\":{},\"numerical_failure\":{}}}",
        counts[0], counts[1], counts[2]
    )
}

fn ortho_receipt_json(receipt: &OrthorectifyReceipt) -> String {
    let source_window = receipt.source_window.map_or_else(
        || "null".to_owned(),
        |window| {
            format!(
                "[{},{},{},{}]",
                window.x, window.y, window.width, window.height
            )
        },
    );
    format!(
        concat!(
            "{{\"source_window\":{},\"valid_pixels\":{},\"failures\":{{",
            "\"horizontal_coordinate\":{},\"terrain_coordinate\":{},",
            "\"terrain_coverage\":{},\"terrain_nodata\":{},\"terrain_vertical\":{},",
            "\"sensor_footprint\":{},\"sensor_numerical\":{},",
            "\"source_coverage\":{},\"source_nodata\":{}}}}}"
        ),
        source_window,
        receipt.valid_pixels,
        receipt.failures.horizontal_coordinate,
        receipt.failures.terrain_coordinate,
        receipt.failures.terrain_coverage,
        receipt.failures.terrain_nodata,
        receipt.failures.terrain_vertical,
        receipt.failures.sensor_footprint,
        receipt.failures.sensor_numerical,
        receipt.failures.source_coverage,
        receipt.failures.source_nodata,
    )
}

fn composite_receipt_json(receipt: &CompositeReceipt) -> String {
    format!(
        concat!(
            "{{\"required_passes\":{},\"passes_completed\":{},",
            "\"candidate_submissions\":{},\"candidate_pixel_submissions\":{},",
            "\"accepted_candidate_pixels\":{},\"output_valid_pixels\":{},",
            "\"output_no_observations\":{},\"output_numerical_failures\":{},",
            "\"workspace_required_bytes\":{},\"workspace_extent_bytes\":{},",
            "\"rejections\":{{\"validity_mask\":{},\"masked_status\":{},",
            "\"outside_source\":{},\"source_nodata\":{},\"coordinate_failure\":{},",
            "\"terrain_failure\":{},\"sensor_failure\":{},\"source_failure\":{},",
            "\"collapsed_upstream_failure\":{}}}}}"
        ),
        receipt.required_passes,
        receipt.passes_completed,
        receipt.candidate_submissions,
        receipt.candidate_pixel_submissions,
        receipt.accepted_candidate_pixels,
        receipt.output_valid_pixels,
        receipt.output_no_observations,
        receipt.output_numerical_failures,
        receipt.workspace_required_bytes,
        receipt.workspace_extent_bytes,
        receipt.rejections.validity_mask,
        receipt.rejections.masked_status,
        receipt.rejections.outside_source,
        receipt.rejections.source_nodata,
        receipt.rejections.coordinate_failure,
        receipt.rejections.terrain_failure,
        receipt.rejections.sensor_failure,
        receipt.rejections.source_failure,
        receipt.rejections.collapsed_upstream_failure,
    )
}

fn identity_packet() -> String {
    let root = repository_root();
    let revision = command_output(&root, "git", &["rev-parse", "HEAD"]);
    let worktree = command_output(&root, "git", &["status", "--porcelain=v1"]);
    let lock_hash = command_output(&root, "sha256sum", &["Cargo.lock"])
        .and_then(|value| value.split_whitespace().next().map(str::to_owned));
    let harness_lock = command_output(&root, "sha256sum", &["benchmarks/qualification/Cargo.lock"])
        .and_then(|value| value.split_whitespace().next().map(str::to_owned));
    let rust = command_output(&root, "rustc", &["-Vv"]);
    let cpu = cpu_model();
    let gpu = gpu_probe();
    let toolkit = command_output(&root, "nvcc", &["--version"]);
    format!(
        concat!(
            "{{\"cugeo_raster_revision\":{},\"worktree_dirty\":{},",
            "\"worktree_status\":{},\"repository_cargo_lock_sha256\":{},",
            "\"harness_cargo_lock_sha256\":{},",
            "\"rust\":{},\"host_cpu\":{},\"gpu_probe\":{},",
            "\"cuda_toolkit_probe\":{},\"compiled_cuda_sms\":null,",
            "\"features\":[\"orthorect\"],",
            "\"cugeo_proj_version\":\"not exposed by the public API\",",
            "\"python\":\"not used\",\"gdal\":\"not used\",",
            "\"npp\":\"not used\",\"cutile\":\"not used\",",
            "\"cuda_oxide\":\"not used\",\"nvtiff\":\"not used\",",
            "\"nvimagecodec\":\"not used\"}}"
        ),
        optional_string(revision.as_deref()),
        worktree.as_deref().is_some_and(|value| !value.is_empty()),
        optional_string(worktree.as_deref()),
        optional_string(lock_hash.as_deref()),
        optional_string(harness_lock.as_deref()),
        optional_string(rust.as_deref()),
        optional_string(cpu.as_deref()),
        optional_string(gpu.as_deref()),
        optional_string(toolkit.as_deref()),
    )
}

fn unsupported_gpu_report(arguments: &Arguments) -> String {
    let root = repository_root();
    let probe = gpu_probe();
    format!(
        concat!(
            "{{\"schema_version\":{},\"role\":\"cugeo-raster-library-qualification\",",
            "\"run_status\":\"unsupported\",\"requested_backend\":\"gpu\",",
            "\"reason\":\"the qualification harness has no public CUDA orthorectification/composite execution lane yet; host was not run as a fallback\",",
            "\"gpu_probe\":{},\"nvcc_probe\":{},\"harness_gpu_feature_compiled\":{},",
            "\"requested_shape\":[{},{},{}],\"requested_scenes\":{}}}"
        ),
        SCHEMA_VERSION,
        optional_string(probe.as_deref()),
        optional_string(command_output(&root, "nvcc", &["--version"]).as_deref()),
        cfg!(feature = "gpu"),
        arguments.height,
        arguments.width,
        arguments.bands,
        arguments.scenes,
    )
}

fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("qualification crate is nested under benchmarks")
        .to_owned()
}

fn command_output(root: &Path, command: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new(command)
        .args(arguments)
        .current_dir(root)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn gpu_probe() -> Option<String> {
    command_output(
        &repository_root(),
        "nvidia-smi",
        &[
            "--query-gpu=name,uuid,driver_version,compute_cap",
            "--format=csv,noheader",
        ],
    )
}

fn cpu_model() -> Option<String> {
    fs::read_to_string("/proc/cpuinfo").ok().and_then(|text| {
        text.lines().find_map(|line| {
            line.strip_prefix("model name\t:")
                .map(|value| value.trim().to_owned())
        })
    })
}

fn resident_bytes() -> Option<u64> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    let kib = text.lines().find_map(|line| {
        line.strip_prefix("VmHWM:")
            .and_then(|value| value.split_whitespace().next())
            .and_then(|value| value.parse::<u64>().ok())
    })?;
    kib.checked_mul(1024)
}

fn optional_string(value: Option<&str>) -> String {
    value.map_or_else(|| "null".into(), json_string)
}

fn optional_u64(value: Option<u64>) -> String {
    value.map_or_else(|| "null".into(), |value| value.to_string())
}

fn optional_hash(value: Option<u64>) -> String {
    value.map_or_else(|| "null".into(), |value| format!("\"{value:016x}\""))
}

fn json_string(value: &str) -> String {
    let mut output = String::with_capacity(value.len() + 2);
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            value if value < ' ' => write!(output, "\\u{:04x}", value as u32).unwrap(),
            value => output.push(value),
        }
    }
    output.push('"');
    output
}

fn display(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn bytes_mut(words: &mut [u64], bytes: usize) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast(), bytes) }
}

struct Fnv1a(u64);

impl Fnv1a {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn add(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x100_0000_01b3);
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

fn hash_bytes(values: &[u8]) -> u64 {
    let mut hash = Fnv1a::new();
    hash.add(values);
    hash.finish()
}

fn hash_u16(values: &[u16]) -> u64 {
    hash_iter(values.iter().flat_map(|value| value.to_le_bytes()))
}

fn hash_u64(values: &[u64]) -> u64 {
    hash_iter(values.iter().flat_map(|value| value.to_le_bytes()))
}

fn hash_i64(values: &[i64]) -> u64 {
    hash_iter(values.iter().flat_map(|value| value.to_le_bytes()))
}

fn hash_f64(values: &[f64]) -> u64 {
    hash_iter(
        values
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes()),
    )
}

fn hash_pixel_status(values: &[PixelStatus]) -> u64 {
    hash_iter(values.iter().map(|value| *value as u8))
}

fn hash_reducer_status(values: &[ReducerStatus]) -> u64 {
    hash_iter(values.iter().map(|value| *value as u8))
}

fn hash_iter(values: impl IntoIterator<Item = u8>) -> u64 {
    let mut hash = Fnv1a::new();
    for value in values {
        hash.add(&[value]);
    }
    hash.finish()
}

fn hash_pair(left: u64, right: u64) -> u64 {
    let mut hash = Fnv1a::new();
    hash.add(&left.to_le_bytes());
    hash.add(&right.to_le_bytes());
    hash.finish()
}
