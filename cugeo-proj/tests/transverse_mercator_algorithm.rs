// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PROJ's `tmerc_default_algo` decides which Transverse Mercator algorithm a
//! `tmerc` or `utm` stage runs, without changing the exported pipeline.
//! Native Transverse Mercator implements Poder/Engsager only, so a plan or
//! route exists exactly when PROJ runs Poder/Engsager for every such stage,
//! and is otherwise refused as unsupported.
//!
//! Each configuration is a private PROJ data directory: the runtime's
//! `proj.db` and a copy of its `proj.ini` with only `tmerc_default_algo`
//! changed. PROJ copies the process's default context, which keeps the first
//! `PROJ_DATA` it reads, into every new context, so each configuration runs
//! in its own child process with `PROJ_DATA` naming its directory. The
//! oracle is the same runtime PROJ in a context whose search path is that
//! directory. Whether PROJ runs Poder/Engsager comes from the oracle: its
//! results must equal, bit for bit, those of the same pipeline with
//! `algo=poder_engsager` on every sample row.
//!
//! Tier: merge.

use cugeo_proj::{resolve, AxisOrder, Error, Plan, ResolutionRequest, RouteStepKind, RowStatus};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

#[repr(C)]
#[derive(Clone, Copy)]
union Coord {
    v: [f64; 4],
}

#[repr(C)]
struct ProjInfo {
    id: *const c_char,
    description: *const c_char,
    definition: *const c_char,
    has_inverse: c_int,
    accuracy: f64,
}

#[link(name = "proj")]
unsafe extern "C" {
    fn proj_context_create() -> *mut c_void;
    fn proj_context_destroy(ctx: *mut c_void) -> *mut c_void;
    fn proj_context_set_search_paths(ctx: *mut c_void, count: c_int, paths: *const *const c_char);
    fn proj_context_set_enable_network(ctx: *mut c_void, enabled: c_int) -> c_int;
    fn proj_context_get_database_path(ctx: *mut c_void) -> *const c_char;
    fn proj_create(ctx: *mut c_void, definition: *const c_char) -> *mut c_void;
    fn proj_create_crs_to_crs(
        ctx: *mut c_void,
        source: *const c_char,
        target: *const c_char,
        area: *mut c_void,
    ) -> *mut c_void;
    fn proj_normalize_for_visualization(ctx: *mut c_void, obj: *const c_void) -> *mut c_void;
    fn proj_pj_info(obj: *mut c_void) -> ProjInfo;
    fn proj_trans(obj: *mut c_void, direction: c_int, coord: Coord) -> Coord;
    fn proj_errno(obj: *const c_void) -> c_int;
    fn proj_errno_reset(obj: *const c_void) -> c_int;
    fn proj_destroy(obj: *mut c_void) -> *mut c_void;
    fn proj_info() -> RuntimeInfo;
}

#[repr(C)]
struct RuntimeInfo {
    major: c_int,
    minor: c_int,
    patch: c_int,
    release: *const c_char,
    version: *const c_char,
    searchpath: *const c_char,
    paths: *const *const c_char,
    path_count: usize,
}

const ALGORITHMS: [&str; 3] = ["poder_engsager", "evenden_snyder", "auto"];
const TOLERANCE_METRES: f64 = 1e-6;
const METRES_PER_DEGREE: f64 = 111_320.0;

fn text(value: *const c_char) -> String {
    assert!(!value.is_null());
    unsafe { CStr::from_ptr(value) }
        .to_string_lossy()
        .into_owned()
}

/// A PROJ context that reads its configuration and database from one
/// directory only.
struct Oracle(*mut c_void);

impl Oracle {
    fn new(directory: Option<&Path>) -> Self {
        let ctx = unsafe { proj_context_create() };
        assert!(!ctx.is_null());
        if let Some(directory) = directory {
            let path = CString::new(directory.to_str().unwrap()).unwrap();
            let paths = [path.as_ptr()];
            unsafe { proj_context_set_search_paths(ctx, 1, paths.as_ptr()) };
        }
        unsafe { proj_context_set_enable_network(ctx, 0) };
        Self(ctx)
    }

    /// The always-xy pipeline PROJ selects from `source` to `target`.
    fn pipeline(&self, source: &str, target: &str) -> String {
        let (source, target) = (CString::new(source).unwrap(), CString::new(target).unwrap());
        let raw = unsafe {
            proj_create_crs_to_crs(
                self.0,
                source.as_ptr(),
                target.as_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert!(!raw.is_null(), "PROJ selects an operation");
        let normalized = unsafe { proj_normalize_for_visualization(self.0, raw) };
        assert!(!normalized.is_null());
        let definition = text(unsafe { proj_pj_info(normalized) }.definition);
        unsafe {
            proj_destroy(normalized);
            proj_destroy(raw);
        }
        definition
    }

    /// Run `definition` forward on each row; `None` for a row PROJ fails.
    fn run(&self, definition: &str, rows: &[(f64, f64)]) -> Vec<Option<(f64, f64)>> {
        let plus: Vec<String> = definition
            .split_whitespace()
            .map(|token| format!("+{}", token.trim_start_matches('+')))
            .collect();
        let definition = CString::new(plus.join(" ")).unwrap();
        let operation = unsafe { proj_create(self.0, definition.as_ptr()) };
        assert!(!operation.is_null(), "PROJ creates {definition:?}");
        let results = rows
            .iter()
            .map(|&(x, y)| unsafe {
                proj_errno_reset(operation);
                let out = proj_trans(
                    operation,
                    1,
                    Coord {
                        v: [x, y, 0.0, f64::INFINITY],
                    },
                );
                let [x, y, ..] = out.v;
                (proj_errno(operation) == 0 && x.is_finite() && y.is_finite()).then_some((x, y))
            })
            .collect();
        unsafe { proj_destroy(operation) };
        results
    }
}

impl Drop for Oracle {
    fn drop(&mut self) {
        unsafe { proj_context_destroy(self.0) };
    }
}

/// `definition` with `algo=poder_engsager`, in place of any `algo` or
/// `approx` it gives, on each `tmerc` and `utm` step.
fn with_poder_engsager(definition: &str) -> String {
    let definition: Vec<&str> = definition
        .split_whitespace()
        .map(|token| token.trim_start_matches('+'))
        .collect();
    definition
        .join(" ")
        .split(" step ")
        .map(|step| {
            let tokens: Vec<&str> = step
                .split_whitespace()
                .filter(|token| {
                    !token.starts_with("algo=")
                        && *token != "approx"
                        && !token.starts_with("approx=")
                })
                .collect();
            if tokens
                .iter()
                .any(|token| matches!(*token, "proj=utm" | "proj=tmerc"))
            {
                format!("{} algo=poder_engsager", tokens.join(" "))
            } else {
                step.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" step ")
}

/// A private PROJ data directory with `tmerc_default_algo = algorithm`.
fn configure(root: &Path, runtime: &Path, algorithm: &str) -> PathBuf {
    let directory = root.join(algorithm);
    std::fs::create_dir_all(&directory).unwrap();
    std::os::unix::fs::symlink(runtime.join("proj.db"), directory.join("proj.db")).unwrap();
    let installed = std::fs::read_to_string(runtime.join("proj.ini")).unwrap_or_default();
    let mut ini: Vec<String> = installed
        .lines()
        .filter(|line| !line.trim_start().starts_with("tmerc_default_algo"))
        .map(str::to_string)
        .collect();
    if !ini.iter().any(|line| line.trim() == "[general]") {
        ini.insert(0, "[general]".into());
    }
    let general = ini
        .iter()
        .position(|line| line.trim() == "[general]")
        .unwrap();
    ini.insert(general + 1, format!("tmerc_default_algo = {algorithm}"));
    std::fs::write(directory.join("proj.ini"), ini.join("\n") + "\n").unwrap();
    directory
}

/// Horizontal distance in metres; geographic rows use a local scale.
fn distance_metres(geographic: bool, a: (f64, f64), b: (f64, f64)) -> f64 {
    if geographic {
        let east = (a.0 - b.0) * METRES_PER_DEGREE * a.1.to_radians().cos();
        let north = (a.1 - b.1) * METRES_PER_DEGREE;
        east.hypot(north)
    } else {
        (a.0 - b.0).hypot(a.1 - b.1)
    }
}

struct Case {
    source: &'static str,
    target: &'static str,
    rows: &'static [(f64, f64)],
    geographic_output: bool,
    /// The algorithm the Transverse Mercator stage asks for with `approx`
    /// or `algo`; `None` leaves it to the context default.
    stage_algorithm: Option<&'static str>,
}

const CASES: &[Case] = &[
    Case {
        source: "EPSG:4326",
        target: "EPSG:32631",
        rows: &[
            (6.0, 0.0),
            (5.5, 10.0),
            (0.5, 60.0),
            (3.0, 30.0),
            (1.0, 83.0),
        ],
        geographic_output: false,
        stage_algorithm: None,
    },
    Case {
        source: "EPSG:32631",
        target: "EPSG:4326",
        rows: &[
            (833_978.556_919_461_3, 0.0),
            (700_000.0, 1_000_000.0),
            (400_000.0, 6_000_000.0),
            (500_000.0, 3_000_000.0),
        ],
        geographic_output: true,
        stage_algorithm: None,
    },
    Case {
        source: "EPSG:32631",
        target: "EPSG:32632",
        rows: &[(833_978.556_919_461_3, 0.0)],
        geographic_output: false,
        stage_algorithm: None,
    },
    Case {
        source: "EPSG:4326",
        target: "EPSG:7777",
        rows: &[(93.25, 10.25), (94.3, 13.7), (92.2, 7.0)],
        geographic_output: false,
        stage_algorithm: None,
    },
    Case {
        source: "EPSG:7777",
        target: "EPSG:4326",
        rows: &[
            (1_000_000.0, 1_000_000.0),
            (1_100_000.0, 1_300_000.0),
            (900_000.0, 700_000.0),
        ],
        geographic_output: true,
        stage_algorithm: None,
    },
    Case {
        source: "EPSG:4326",
        target: "EPSG:8035",
        rows: &[(-62.0, 10.0), (-60.5, 12.0)],
        geographic_output: false,
        stage_algorithm: None,
    },
    Case {
        source: "EPSG:4326",
        target: "+proj=utm +zone=31 +ellps=WGS84 +algo=poder_engsager +type=crs",
        rows: &[(6.0, 0.0), (5.5, 10.0)],
        geographic_output: false,
        stage_algorithm: Some("poder_engsager"),
    },
    Case {
        source: "EPSG:4326",
        target: "+proj=utm +zone=31 +ellps=WGS84 +algo=evenden_snyder +type=crs",
        rows: &[(6.0, 0.0), (5.5, 10.0)],
        geographic_output: false,
        stage_algorithm: Some("evenden_snyder"),
    },
    Case {
        source: "EPSG:4326",
        target: "+proj=utm +zone=31 +ellps=WGS84 +algo=auto +type=crs",
        rows: &[(6.0, 0.0), (5.5, 10.0)],
        geographic_output: false,
        stage_algorithm: Some("auto"),
    },
    Case {
        source: "EPSG:4326",
        target: "+proj=utm +zone=31 +ellps=WGS84 +approx +type=crs",
        rows: &[(6.0, 0.0), (5.5, 10.0)],
        geographic_output: false,
        stage_algorithm: Some("evenden_snyder"),
    },
    Case {
        source: "EPSG:4326",
        target: "+proj=utm +zone=31 +ellps=WGS84 +approx=true +type=crs",
        rows: &[(6.0, 0.0), (5.5, 10.0)],
        geographic_output: false,
        stage_algorithm: Some("evenden_snyder"),
    },
    Case {
        source: "EPSG:4326",
        target: "+proj=utm +zone=31 +ellps=WGS84 +approx=T +type=crs",
        rows: &[(6.0, 0.0), (5.5, 10.0)],
        geographic_output: false,
        stage_algorithm: Some("evenden_snyder"),
    },
    Case {
        source: "EPSG:4326",
        target: "+proj=utm +zone=31 +ellps=WGS84 +approx=false +type=crs",
        rows: &[(6.0, 0.0), (5.5, 10.0)],
        geographic_output: false,
        stage_algorithm: None,
    },
    Case {
        source: "EPSG:4326",
        target: "+proj=utm +zone=31 +ellps=WGS84 +approx +algo=poder_engsager +type=crs",
        rows: &[(6.0, 0.0), (5.5, 10.0)],
        geographic_output: false,
        stage_algorithm: Some("evenden_snyder"),
    },
    Case {
        source: "EPSG:4326",
        target: "+proj=utm +zone=31 +ellps=WGS84 +approx=false +algo=poder_engsager +type=crs",
        rows: &[(6.0, 0.0), (5.5, 10.0)],
        geographic_output: false,
        stage_algorithm: Some("poder_engsager"),
    },
];

/// What the oracle in one configuration says about one case.
struct Expected {
    rows: Vec<Option<(f64, f64)>>,
    /// PROJ runs Poder/Engsager for every Transverse Mercator stage.
    poder_engsager: bool,
}

fn expected(oracle: &Oracle, case: &Case) -> Expected {
    let pipeline = oracle.pipeline(case.source, case.target);
    let rows = oracle.run(&pipeline, case.rows);
    let forced = oracle.run(&with_poder_engsager(&pipeline), case.rows);
    assert!(rows.iter().all(Option::is_some), "{pipeline}: {rows:?}");
    let bits = |rows: &[Option<(f64, f64)>]| -> Vec<(u64, u64)> {
        rows.iter()
            .map(|row| row.map(|(x, y)| (x.to_bits(), y.to_bits())).unwrap())
            .collect()
    };
    Expected {
        poder_engsager: bits(&rows) == bits(&forced),
        rows,
    }
}

/// Check a plan that exists against its configuration's oracle: every
/// Transverse Mercator stage reports Poder/Engsager and its origin. The rows
/// run through `Plan::transform_slices`, whose host executors are PROJ in the
/// plan's context, so their agreement with the oracle shows only that the
/// child's PROJ context honours the configured `tmerc_default_algo`.
/// `python_tests/test_cuda_transverse_mercator_algorithm.py` compares native
/// rows.
fn check_plan(plan: &Plan, case: &Case, algorithm: &str, expected: &Expected) {
    let explain: serde_json::Value = serde_json::from_str(&plan.explain_json()).unwrap();
    let selections: Vec<_> = explain["stage_graph"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|stage| stage.get("transverse_mercator"))
        .collect();
    assert!(!selections.is_empty(), "{}: {explain}", case.target);
    let (requested, origin) = match case.stage_algorithm {
        Some(explicit) => (explicit, "stage"),
        None => (algorithm, "context_default"),
    };
    for selection in selections {
        assert_eq!(selection["effective"], "poder_engsager", "{}", case.target);
        assert_eq!(selection["requested"], requested, "{}", case.target);
        assert_eq!(selection["origin"], origin, "{}", case.target);
    }
    let (x, y): (Vec<f64>, Vec<f64>) = case.rows.iter().copied().unzip();
    let (out_x, out_y, status, _) = plan.transform_slices(&x, &y, None).unwrap();
    for (row, expected) in expected.rows.iter().enumerate() {
        let expected = expected.unwrap();
        assert_eq!(status[row], RowStatus::Ok, "{} row {row}", case.target);
        let error = distance_metres(case.geographic_output, (out_x[row], out_y[row]), expected);
        assert!(
            error <= TOLERANCE_METRES,
            "{} -> {} row {row}: {error} m from PROJ with {algorithm}",
            case.source,
            case.target
        );
    }
}

/// A refusal is unsupported, of the missing-capability class, and names the
/// algorithm PROJ runs and where it comes from.
fn assert_refusal_message(message: &str, algorithm: &str, origin: &str) {
    assert!(message.contains("missing capability: "), "{message}");
    assert!(
        message.contains(&format!(
            "runs Transverse Mercator algorithm {algorithm}, from {origin};"
        )),
        "{message}"
    );
}

fn check_refusal(result: cugeo_proj::Result<Plan>, case: &Case, algorithm: &str) {
    let (effective, origin) = match case.stage_algorithm {
        Some(explicit) => (explicit, "the stage"),
        None => (algorithm, "the PROJ context default"),
    };
    match result {
        Err(Error::Unsupported(message)) => {
            assert_refusal_message(&message, effective, origin);
        }
        Err(error) => panic!(
            "{} -> {}: expected unsupported, got {error}",
            case.source, case.target
        ),
        Ok(_) => panic!(
            "{} -> {}: PROJ with {algorithm} does not run Poder/Engsager, but a native plan exists",
            case.source, case.target
        ),
    }
}

const CHILD_ALGORITHM: &str = "CUGEO_PROJ_TEST_TMERC_DEFAULT_ALGO";
const CHILD: &str = "one_configured_transverse_mercator_algorithm";

fn runtime_data_directory() -> PathBuf {
    let ctx = Oracle::new(None);
    let database = unsafe { proj_context_get_database_path(ctx.0) };
    PathBuf::from(text(database))
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn configured_transverse_mercator_algorithm_decides_native_selection() {
    let runtime = runtime_data_directory();
    let root =
        std::env::temp_dir().join(format!("cugeo-proj-tmerc-algorithm-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let user_directory = root.join("user");
    std::fs::create_dir_all(&user_directory).unwrap();
    let configurations: Vec<(&str, PathBuf)> = ALGORITHMS
        .into_iter()
        .map(|algorithm| (algorithm, configure(&root, &runtime, algorithm)))
        .collect();
    let version = unsafe { proj_info() };
    eprintln!(
        "runtime PROJ {}.{}.{}, data {}",
        version.major,
        version.minor,
        version.patch,
        runtime.display()
    );

    // The configurations select different reference answers for the same
    // exported pipeline; otherwise an ignored configuration would pass.
    let oracles: Vec<Oracle> = configurations
        .iter()
        .map(|(_, directory)| Oracle::new(Some(directory)))
        .collect();
    let reported = &CASES[0];
    let pipelines: Vec<String> = oracles
        .iter()
        .map(|oracle| oracle.pipeline(reported.source, reported.target))
        .collect();
    assert!(pipelines.iter().all(|pipeline| *pipeline == pipelines[0]));
    let at_6_0: Vec<(f64, f64)> = oracles
        .iter()
        .map(|oracle| oracle.run(&pipelines[0], &[(6.0, 0.0)])[0].unwrap())
        .collect();
    let difference = distance_metres(false, at_6_0[0], at_6_0[1]);
    eprintln!(
        "EPSG:4326 -> EPSG:32631 at (6, 0): poder_engsager {:?}, evenden_snyder {:?}, auto {:?}, difference {difference} m",
        at_6_0[0], at_6_0[1], at_6_0[2]
    );
    assert!(
        difference > 10.0 * TOLERANCE_METRES,
        "Poder/Engsager and Evenden/Snyder differ by {difference} m at (6, 0)"
    );
    let near_meridian: Vec<_> = oracles
        .iter()
        .map(|oracle| oracle.run(&pipelines[0], &[(5.5, 10.0)])[0].unwrap())
        .collect();
    assert_eq!(
        near_meridian[2], near_meridian[1],
        "auto runs Evenden/Snyder"
    );
    assert_ne!(near_meridian[2], near_meridian[0]);

    for (algorithm, directory) in &configurations {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                CHILD,
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("PROJ_DATA", directory)
            .env("PROJ_USER_WRITABLE_DIRECTORY", &user_directory)
            .env(CHILD_ALGORITHM, algorithm)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        eprint!("{stderr}");
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "configuration {algorithm}:\n{stdout}\n{stderr}"
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// The public surface in the configuration that `PROJ_DATA` names.
#[test]
#[ignore = "configured_transverse_mercator_algorithm_decides_native_selection runs it in a configured child process"]
fn one_configured_transverse_mercator_algorithm() {
    let algorithm = std::env::var(CHILD_ALGORITHM).expect("run by the configuring test");
    let algorithm = ALGORITHMS
        .into_iter()
        .find(|known| *known == algorithm)
        .unwrap();
    let directory = PathBuf::from(std::env::var_os("PROJ_DATA").unwrap());
    assert_eq!(runtime_data_directory(), directory);
    let oracle = Oracle::new(Some(&directory));
    let mut counts = [0usize; 2];
    for case in CASES {
        let expected = expected(&oracle, case);
        let result = Plan::from_crs(case.source, case.target, None);
        if expected.poder_engsager {
            let plan = result.unwrap_or_else(|error| {
                panic!(
                    "{} -> {} with {algorithm}: {error}",
                    case.source, case.target
                )
            });
            check_plan(&plan, case, algorithm, &expected);
            counts[0] += 1;
        } else {
            check_refusal(result, case, algorithm);
            counts[1] += 1;
        }
    }

    // A two-dimensional route with a GRS80 UTM stage on each side.
    let resolution = resolve(&ResolutionRequest {
        preparation: None,
        source: "EPSG:28355",
        target: "EPSG:7855",
        area_of_interest: None,
        resources: None,
        pin: None,
        epoch: None,
    })
    .unwrap();
    assert_eq!(resolution.transverse_mercator_default.name(), algorithm);
    let pipeline = &resolution.selected.always_xy_definition;
    let rows = [(320_000.0, 5_800_000.0), (500_000.0, 6_000_000.0)];
    let configured = oracle.run(pipeline, &rows);
    assert!(configured.iter().all(Option::is_some), "{pipeline}");
    let poder_engsager = configured == oracle.run(&with_poder_engsager(pipeline), &rows);
    let route = resolution.prepare_route(AxisOrder::AlwaysXy, None);
    let host = resolution.prepare_host(AxisOrder::AlwaysXy, None);
    if poder_engsager {
        let route = route.unwrap();
        let selections: Vec<_> = route
            .steps
            .iter()
            .filter_map(|step| match &step.kind {
                RouteStepKind::Projection(projection) => Some(projection.transverse_mercator),
                _ => None,
            })
            .collect();
        assert_eq!(selections.len(), 2);
        for selection in selections {
            assert_eq!(selection.unwrap().effective.name(), "poder_engsager");
        }
        host.unwrap();
        counts[0] += 1;
    } else {
        for result in [route.map(|_| ()), host.map(|_| ())] {
            match result {
                Err(Error::Unsupported(message)) => {
                    assert_refusal_message(&message, algorithm, "the PROJ context default")
                }
                other => panic!("route with {algorithm}: expected unsupported, got {other:?}"),
            }
        }
        counts[1] += 1;
    }
    eprintln!(
        "{algorithm}: native selections {}, refusals {}",
        counts[0], counts[1]
    );
    assert!(counts[0] != 0 && counts[1] != 0);
}
