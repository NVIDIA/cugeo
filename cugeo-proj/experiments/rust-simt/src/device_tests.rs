// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

#[repr(C)]
union Coordinate {
    values: [f64; 4],
}

#[link(name = "proj")]
unsafe extern "C" {
    fn proj_context_create() -> *mut c_void;
    fn proj_create(context: *mut c_void, definition: *const std::ffi::c_char) -> *mut c_void;
    fn proj_get_ellipsoid(context: *mut c_void, object: *mut c_void) -> *mut c_void;
    fn proj_ellipsoid_get_parameters(
        context: *mut c_void,
        ellipsoid: *mut c_void,
        major: *mut f64,
        minor: *mut f64,
        computed: *mut std::ffi::c_int,
        inverse_flattening: *mut f64,
    ) -> std::ffi::c_int;
    fn proj_lp_dist(operation: *mut c_void, first: Coordinate, second: Coordinate) -> f64;
    fn proj_context_destroy(context: *mut c_void);
    fn proj_create_crs_to_crs(
        context: *mut c_void,
        source: *const std::ffi::c_char,
        target: *const std::ffi::c_char,
        area: *mut c_void,
    ) -> *mut c_void;
    fn proj_normalize_for_visualization(
        context: *mut c_void,
        operation: *mut c_void,
    ) -> *mut c_void;
    fn proj_destroy(operation: *mut c_void);
    fn proj_trans(
        operation: *mut c_void,
        direction: std::ffi::c_int,
        coordinate: Coordinate,
    ) -> Coordinate;
    fn proj_errno_reset(operation: *mut c_void) -> std::ffi::c_int;
    fn proj_errno(operation: *mut c_void) -> std::ffi::c_int;
}

struct Reference {
    context: *mut c_void,
    operation: *mut c_void,
    metric: *mut c_void,
}

impl Reference {
    fn new(source: &str, target: &str) -> TestResult<Self> {
        let source = std::ffi::CString::new(source)?;
        let target = std::ffi::CString::new(target)?;
        let context = unsafe { proj_context_create() };
        assert!(!context.is_null());
        let raw = unsafe {
            proj_create_crs_to_crs(
                context,
                source.as_ptr(),
                target.as_ptr(),
                std::ptr::null_mut(),
            )
        };
        if raw.is_null() {
            unsafe { proj_context_destroy(context) };
            return Err("independent PROJ operation unavailable".into());
        }
        let operation = unsafe { proj_normalize_for_visualization(context, raw) };
        unsafe { proj_destroy(raw) };
        if operation.is_null() {
            unsafe { proj_context_destroy(context) };
            return Err("independent visualized PROJ operation unavailable".into());
        }
        let crs = unsafe { proj_create(context, source.as_ptr()) };
        let ellipsoid = unsafe { proj_get_ellipsoid(context, crs) };
        assert!(!ellipsoid.is_null());
        let (mut major, mut minor, mut computed, mut inverse_flattening) = (0.0, 0.0, 0, 0.0);
        let status = unsafe {
            proj_ellipsoid_get_parameters(
                context,
                ellipsoid,
                &mut major,
                &mut minor,
                &mut computed,
                &mut inverse_flattening,
            )
        };
        unsafe {
            proj_destroy(ellipsoid);
            proj_destroy(crs);
        }
        assert_ne!(status, 0);
        let definition =
            std::ffi::CString::new(format!("+proj=longlat +a={major:.17} +b={minor:.17}"))?;
        let metric = unsafe { proj_create(context, definition.as_ptr()) };
        assert!(!metric.is_null());
        Ok(Self {
            context,
            operation,
            metric,
        })
    }

    fn distance(&self, actual: (f64, f64), expected: (f64, f64)) -> f64 {
        let limit = (core::f64::consts::PI + 1e-12).to_degrees();
        let near_discontinuity = |longitude: f64| {
            (longitude.abs() - limit)
                .abs()
                .min((longitude.abs() - (360.0 - limit)).abs())
                <= 4.0 * (180.0f64.next_up() - 180.0)
        };
        assert!(
            (actual.0 - expected.0).abs() <= 180.0
                || (near_discontinuity(actual.0) && near_discontinuity(expected.0)),
            "longitude representation: {actual:?} != {expected:?}"
        );
        unsafe {
            proj_lp_dist(
                self.metric,
                Coordinate {
                    values: [actual.0.to_radians(), actual.1.to_radians(), 0.0, 0.0],
                },
                Coordinate {
                    values: [expected.0.to_radians(), expected.1.to_radians(), 0.0, 0.0],
                },
            )
        }
    }

    fn transform(&self, x: &[f64], y: &[f64]) -> TestResult<(Vec<f64>, Vec<f64>, Vec<u8>)> {
        assert_eq!(x.len(), y.len());
        let mut result = (Vec::new(), Vec::new(), Vec::new());
        for (&x, &y) in x.iter().zip(y) {
            unsafe { proj_errno_reset(self.operation) };
            let output = unsafe {
                proj_trans(
                    self.operation,
                    1,
                    Coordinate {
                        values: [x, y, 0.0, 0.0],
                    },
                )
                .values
            };
            let error = unsafe { proj_errno(self.operation) };
            let status = if !x.is_finite() || !y.is_finite() {
                2
            } else if error == 0 && output[0].is_finite() && output[1].is_finite() {
                0
            } else if error == 2049 || error == 2050 {
                3
            } else {
                4
            };
            result.0.push(output[0]);
            result.1.push(output[1]);
            result.2.push(status);
        }
        Ok(result)
    }
}

impl Drop for Reference {
    fn drop(&mut self) {
        unsafe {
            proj_destroy(self.metric);
            proj_destroy(self.operation);
            proj_context_destroy(self.context);
        }
    }
}

#[cuda_module]
mod rounding {
    use super::*;

    #[kernel]
    pub fn nearest_even(input: &[f64], mut output: DisjointSlice<f64>) {
        let index = thread::index_1d().get();
        if index >= input.len() {
            return;
        }
        if let Some(value) = output.get_mut(thread::index_1d()) {
            *value = crate::round_ties_even(input[index]);
        }
    }
}

#[test]
#[ignore = "on-demand: requires the pinned CUDA Oxide build and a CUDA device"]
fn device_rounding_matches_independent_host_math() -> TestResult {
    let mut values = vec![
        0.0,
        -0.0,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for exponent in -1074..=1023 {
        let value = if exponent < -1022 {
            f64::from_bits(1 << (exponent + 1074))
        } else {
            f64::from_bits(((exponent + 1023) as u64) << 52)
        };
        for value in [value, -value] {
            values.extend([value.next_down(), value, value.next_up()]);
        }
    }
    for integer in -1024..=1024 {
        let value = integer as f64 + 0.5;
        values.extend([value.next_down(), value, value.next_up()]);
    }
    let context = CudaContext::new(0)?;
    let stream = context.new_stream()?;
    let module = rounding::load(&context)?;
    let input = DeviceBuffer::from_host(&stream, &values)?;
    let mut output = DeviceBuffer::zeroed(&stream, values.len())?;
    unsafe {
        module.nearest_even(
            &stream,
            LaunchConfig::for_num_elems(values.len() as u32),
            &input,
            &mut output,
        )?;
    }
    for (value, actual) in values.iter().zip(output.to_host_vec(&stream)?) {
        let expected = libm::rint(*value);
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "rounding input {value:?}"
            );
        }
    }
    println!("FP64 independent host libm comparisons: {}", values.len());
    Ok(())
}

#[test]
#[ignore = "on-demand: requires the pinned CUDA Oxide build and a CUDA device"]
fn utm_consumers_match_runtime_proj() -> TestResult {
    run_exhaustive(false)
}

fn project(
    source: &str,
    target: &str,
    x: &[f64],
    y: &[f64],
) -> TestResult<(Vec<f64>, Vec<f64>, Vec<u8>)> {
    let plan = cugeo_proj::Plan::from_crs(source, target, None)?;
    let stages = plan.experimental_cuda_stages()?;
    assert_eq!(stages.len(), 1);
    let wire = &stages[0];
    let context = CudaContext::new(0)?;
    let stream = context.new_stream()?;
    let dx = DeviceBuffer::from_host(&stream, x)?;
    let dy = DeviceBuffer::from_host(&stream, y)?;
    let mut ox = DeviceBuffer::zeroed(&stream, x.len())?;
    let mut oy = DeviceBuffer::zeroed(&stream, x.len())?;
    let mut status = DeviceBuffer::zeroed(&stream, x.len())?;
    let launch = LaunchConfig::for_num_elems(x.len() as u32);
    macro_rules! execute {
        ($load:path, $kernel:ident, $($argument:expr),+ $(,)?) => {{
            let module = $load(&context)?;
            unsafe { module.$kernel(&stream, launch, &dx, &dy, &mut ox, &mut oy, &mut status, $($argument),+)?; }
            Ok((ox.to_host_vec(&stream)?, oy.to_host_vec(&stream)?, status.to_host_vec(&stream)?))
        }};
    }
    use cuda_argument_layouts::method;
    match wire.method {
        method::WEB_MERCATOR | method::MERCATOR | method::EQUIDISTANT_CYLINDRICAL => {
            let p = cylindrical::CylindricalPlan::from_wire(wire)?;
            execute!(
                cylindrical::kernels::load,
                cylindrical_transform,
                p.method,
                p.direction,
                p.parameters
            )
        }
        method::POLAR_STEREOGRAPHIC | method::LAMBERT_CONFORMAL_CONIC => {
            let p = conformal::ConformalPlan::from_wire(wire)?;
            execute!(
                conformal::kernels::load,
                conformal_transform,
                p.method,
                p.direction,
                p.parameters
            )
        }
        method::CYLINDRICAL_EQUAL_AREA | method::ALBERS_EQUAL_AREA => {
            let p = equal_area::EqualAreaPlan::from_wire(wire)?;
            execute!(
                equal_area::kernels::load,
                equal_area_transform,
                p.method,
                p.direction,
                p.variant,
                p.parameters
            )
        }
        method::AZIMUTHAL_EQUIDISTANT | method::ORTHOGRAPHIC => {
            let p = azimuthal::AzimuthalPlan::from_wire(wire)?;
            execute!(
                azimuthal::kernels::load,
                azimuthal_transform,
                p.method,
                p.direction,
                p.parameters
            )
        }
        method::SINUSOIDAL => {
            let p = sinu_robin::SinuRobinPlan::from_wire(wire)?;
            execute!(
                sinu_robin::kernels::load,
                sinu_robin_transform,
                p.method,
                p.direction,
                p.parameters
            )
        }
        method::EQUAL_EARTH => {
            let p = world::WorldPlan::from_wire(wire)?;
            execute!(
                world::kernels::load,
                world_transform,
                p.method,
                p.direction,
                p.parameters
            )
        }
        method::GEOSTATIONARY => {
            let specialized::SpecializedPlan::Geos {
                direction,
                sweep,
                parameters,
            } = specialized::SpecializedPlan::from_wire(wire)?
            else {
                panic!("expected geostationary plan");
            };
            execute!(
                specialized::kernels::load,
                geostationary_transform,
                direction,
                sweep,
                parameters
            )
        }
        method::WINKEL_TRIPEL | method::OBLIQUE_STEREOGRAPHIC => {
            match repair::RepairPlan::from_wire(wire)? {
                repair::RepairPlan::Wintri {
                    direction,
                    parameters,
                } => execute!(
                    repair::kernels::load,
                    winkel_tripel_transform,
                    direction,
                    parameters
                ),
                repair::RepairPlan::Sterea {
                    direction,
                    parameters,
                } => execute!(
                    repair::kernels::load,
                    oblique_stereographic_transform,
                    direction,
                    parameters
                ),
            }
        }
        _ => panic!("unexpected projection method {}", wire.method),
    }
}

#[test]
#[ignore = "on-demand: requires the pinned CUDA Oxide build and a CUDA device"]
fn longitude_consumers_match_runtime_proj() -> TestResult {
    let registry: serde_json::Value =
        serde_json::from_str(include_str!("../../../registry/operations.json"))?;
    for id in [
        "epsg-3395-world-mercator",
        "epsg-3994-mercator-variant-b",
        "epsg-3031-polar-stereographic-b-south",
        "epsg-6933-ellipsoidal-cea",
        "custom-aeqd-north-polar-authalic-sphere",
        "custom-sinusoidal-authalic-sphere",
        "epsg-8857-equal-earth-greenwich",
        "epsg-8858-equal-earth-americas",
        "custom-geos-sweep-x",
        "custom-winkel-tripel-conventional",
        "custom-winkel-tripel-lat1-zero",
        "epsg-8859-equal-earth-asia-pacific",
        "custom-aeqd-oblique-authalic-sphere",
        "custom-lcc-1sp-north",
        "custom-lcc-1sp-south",
        "custom-aea-ellipsoidal-north",
        "epsg-9191-niwa-albers",
        "custom-wgs84-oblique-stereographic",
    ] {
        let profile = registry["operations"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|operation| operation["profiles"].as_array().unwrap())
            .find(|profile| profile["id"] == id)
            .unwrap_or_else(|| panic!("missing canonical profile {id}"));
        let source = profile["source"].as_str().unwrap();
        let target = profile["target"].as_str().unwrap();
        let domain = &profile["implementation_limits"]["forward"];
        let bounds = domain
            .get("longitude_degrees")
            .unwrap_or(&domain["longitude_representation_degrees"]);
        let intervals: Vec<(f64, f64)> = if let Some(parts) = bounds.get("union") {
            parts
                .as_array()
                .unwrap()
                .iter()
                .map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
                .collect()
        } else {
            vec![(bounds[0].as_f64().unwrap(), bounds[1].as_f64().unwrap())]
        };
        let south = domain["latitude_degrees"][0].as_f64().unwrap();
        let north = domain["latitude_degrees"][1].as_f64().unwrap();
        let mut longitudes = Vec::new();
        for &(lower, upper) in &intervals {
            longitudes.extend([
                lower,
                lower.next_up(),
                upper.next_down(),
                upper,
                0.5 * (lower + upper),
            ]);
        }
        for longitude in [-170.0f64, -135.0, -100.0, -0.0, 0.0, 100.0, 135.0, 170.0] {
            if intervals
                .iter()
                .any(|&(lower, upper)| longitude >= lower && longitude <= upper)
            {
                longitudes.extend(
                    [longitude.next_down(), longitude, longitude.next_up()]
                        .into_iter()
                        .filter(|x| {
                            intervals
                                .iter()
                                .any(|&(lower, upper)| *x >= lower && *x <= upper)
                        }),
                );
            }
        }
        for parameter in profile["parameters"].as_array().unwrap() {
            if matches!(
                parameter["id"].as_str(),
                Some(
                    "central_meridian"
                        | "longitude_of_false_origin"
                        | "longitude_of_natural_origin"
                )
            ) {
                if let Some(origin) = parameter["value"].as_f64() {
                    for longitude in [origin - 180.0, origin + 180.0] {
                        for x in [longitude.next_down(), longitude, longitude.next_up()] {
                            if intervals
                                .iter()
                                .any(|&(lower, upper)| x >= lower && x <= upper)
                            {
                                longitudes.push(x);
                            }
                        }
                    }
                }
            }
        }
        if id == "custom-geos-sweep-x" {
            longitudes = vec![
                -60.0,
                (-60.0f64).next_up(),
                -0.0,
                0.0,
                60.0f64.next_down(),
                60.0,
            ];
        }
        let mut lon = Vec::new();
        let mut lat = Vec::new();
        for latitude in [
            0.25 * south + 0.75 * north,
            0.5 * (south + north),
            0.75 * south + 0.25 * north,
        ] {
            for longitude in &longitudes {
                lon.push(*longitude);
                lat.push(latitude);
            }
        }
        let forward = Reference::new(source, target)?;
        let expected = forward.transform(&lon, &lat)?;
        let actual = project(source, target, &lon, &lat)?;
        for row in 0..lon.len() {
            assert_eq!(expected.2[row] as u8, 0, "oracle {id} row {row}");
            assert_eq!(actual.2[row], 0, "forward {id} row {row}");
            let error = (actual.0[row] - expected.0[row]).hypot(actual.1[row] - expected.1[row]);
            assert!(
                error <= 1e-6,
                "forward {id} row {row} at ({}, {}): actual ({}, {}), reference ({}, {}), error {error} metres",
                lon[row],
                lat[row],
                actual.0[row],
                actual.1[row],
                expected.0[row],
                expected.1[row]
            );
        }
        let inverse = Reference::new(target, source)?;
        let expected_inverse = inverse.transform(&expected.0, &expected.1)?;
        let actual_inverse = project(target, source, &expected.0, &expected.1)?;
        let reprojection = forward.transform(&actual_inverse.0, &actual_inverse.1)?;
        for row in 0..lon.len() {
            assert_eq!(
                actual_inverse.2[row], expected_inverse.2[row] as u8,
                "inverse {id} row {row}"
            );
            assert_eq!(actual_inverse.2[row], 0, "inverse {id} row {row}");
            assert_eq!(reprojection.2[row] as u8, 0);
            let coordinate_error = forward.distance(
                (actual_inverse.0[row], actual_inverse.1[row]),
                (expected_inverse.0[row], expected_inverse.1[row]),
            );
            assert!(
                coordinate_error <= 1e-6,
                "direct inverse {id} row {row}: {coordinate_error} metres"
            );
            let error = (reprojection.0[row] - expected.0[row])
                .hypot(reprojection.1[row] - expected.1[row]);
            assert!(error <= 1e-6, "inverse {id} row {row}: {error} metres");
        }
        for (from, to) in [(source, target), (target, source)] {
            let failed = project(from, to, &[f64::NAN, f64::INFINITY], &[0.0, 0.0])?;
            assert_eq!(failed.2, [2, 2]);
            assert!(
                failed
                    .0
                    .iter()
                    .chain(&failed.1)
                    .all(|value| value.is_nan() && value.to_bits() & (1 << 51) != 0)
            );
        }
        println!(
            "{id}: {} forward and {} inverse runtime PROJ comparisons, 4 invalid rows",
            lon.len(),
            lon.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "on-demand: requires the pinned CUDA Oxide build and a CUDA device"]
fn cylindrical_normalization_matches_runtime_proj() -> TestResult {
    let registry: serde_json::Value =
        serde_json::from_str(include_str!("../../../registry/operations.json"))?;
    for id in [
        "epsg-3857-web-mercator",
        "epsg-3395-world-mercator",
        "epsg-3994-mercator-variant-b",
        "epsg-4087-world-equidistant-cylindrical",
        "custom-eqc-lat-ts-30",
    ] {
        let profile = registry["operations"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|operation| operation["profiles"].as_array().unwrap())
            .find(|profile| profile["id"] == id)
            .unwrap();
        let domain = &profile["implementation_limits"]["forward"];
        let bounds = domain
            .get("longitude_degrees")
            .unwrap_or(&domain["longitude_representation_degrees"]);
        let lower = bounds[0].as_f64().unwrap();
        let upper = bounds[1].as_f64().unwrap();
        let south = domain["latitude_degrees"][0].as_f64().unwrap();
        let north = domain["latitude_degrees"][1].as_f64().unwrap();
        let origin = profile["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .find(|parameter| parameter["id"] == "central_meridian")
            .unwrap()["value"]
            .as_f64()
            .unwrap();
        let limit = (core::f64::consts::PI + 1e-12).to_degrees();
        let mut seeds = vec![-540.0f64, -360.0, -180.0, -0.0, 0.0, 180.0, 360.0, 540.0];
        for offset in [-limit, -180.0, 180.0, limit] {
            seeds.push(origin + offset);
        }
        let mut longitude = Vec::new();
        let mut latitude = Vec::new();
        for lat in [
            0.25 * south + 0.75 * north,
            0.0,
            0.75 * south + 0.25 * north,
        ] {
            for seed in &seeds {
                for lon in [seed.next_down(), *seed, seed.next_up()] {
                    if lon >= lower && lon <= upper {
                        longitude.push(lon);
                        latitude.push(lat);
                    }
                }
            }
        }
        assert!(!longitude.is_empty());
        let source = profile["source"].as_str().unwrap();
        let target = profile["target"].as_str().unwrap();
        let reference = Reference::new(source, target)?;
        let expected = reference.transform(&longitude, &latitude)?;
        let actual = project(source, target, &longitude, &latitude)?;
        let mut maximum_error = 0.0f64;
        for row in 0..longitude.len() {
            assert_eq!(expected.2[row], 0, "oracle {id} row {row}");
            assert_eq!(actual.2[row], 0, "forward {id} row {row}");
            let error = (actual.0[row] - expected.0[row]).hypot(actual.1[row] - expected.1[row]);
            assert!(
                error <= 1e-6,
                "normalization {id} at ({}, {}): actual ({}, {}), reference ({}, {}), error {error} metres",
                longitude[row],
                latitude[row],
                actual.0[row],
                actual.1[row],
                expected.0[row],
                expected.1[row]
            );
            maximum_error = maximum_error.max(error);
        }
        println!(
            "{id}: {} normalization comparisons, maximum {maximum_error} metres",
            longitude.len()
        );
    }
    Ok(())
}
