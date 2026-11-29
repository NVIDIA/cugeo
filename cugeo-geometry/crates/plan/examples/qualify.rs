// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reproducible, GPU-independent binder qualification. Allocator instrumentation
//! lives in this single-threaded executable, never in the safe compiler library.
#[path = "../tests/common/mod.rs"]
mod fixture;
use cugeo_geometry_plan::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

static TRACK: AtomicBool = AtomicBool::new(false);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);
struct CountingAllocator;
// SAFETY: Every operation forwards the original pointer/layout to System. The
// atomics observe allocation requests without allocating or affecting ownership.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            CALLS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            BYTES.fetch_add(new_size, Ordering::Relaxed);
            CALLS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(p, layout, new_size) }
    }
}
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn chain() -> (NormalizedPlan, SchemaSnapshot) {
    let mut s = SchemaSnapshot::default();
    s.parameters
        .insert("predicate".into(), ValueType::boolean(true));
    let mut expressions = vec![fixture::expression(
        0,
        ExprKind::Parameter {
            name: "predicate".into(),
        },
    )];
    for i in 1..=96 {
        expressions.push(fixture::call(i, "core:not", &[i - 1]));
    }
    (
        NormalizedPlan {
            schema_digest: cugeo_geometry_plan::plan_schema_digest(),
            relations: vec![],
            expressions,
            root: Root::Evaluate {
                left: None,
                right: None,
                expression: ExprId(96),
                policy: PairPolicy::ScalarScalar,
                nulls: NullConversion::Preserve,
            },
        },
        s,
    )
}
fn main() {
    assert!(!cfg!(debug_assertions), "qualification requires --release");
    let gates: serde_json::Value =
        serde_json::from_str(include_str!("../tests/fixtures/qualification-gates.json")).unwrap();
    let cases = [
        (
            fixture::joined(JoinKind::Inner, true),
            fixture::schema(Shape::Relation),
        ),
        chain(),
    ];
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let mut results = vec![];
    for ((p, s), gate) in cases.iter().zip(gates["cases"].as_array().unwrap()) {
        fixture::bound(p, s); // explicit process warm-up
        let mut times = vec![];
        let mut max_bytes = 0;
        let mut max_calls = 0;
        let mut wire_bytes = 0;
        for _ in 0..100 {
            BYTES.store(0, Ordering::Relaxed);
            CALLS.store(0, Ordering::Relaxed);
            TRACK.store(true, Ordering::SeqCst);
            let start = Instant::now();
            let outcome = bind(
                std::hint::black_box(p),
                std::hint::black_box(s),
                &env,
                &limits,
            );
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            TRACK.store(false, Ordering::SeqCst);
            max_bytes = max_bytes.max(BYTES.load(Ordering::Relaxed));
            max_calls = max_calls.max(CALLS.load(Ordering::Relaxed));
            let BindingOutcome::Bound { plan, .. } = outcome else {
                panic!("{outcome:?}")
            };
            wire_bytes = serde_json::to_vec(&plan.to_wire()).unwrap().len();
            times.push(elapsed);
        }
        times.sort_by(f64::total_cmp);
        let p95 = times[94];
        let passed = p95 <= gate["max_p95_ms"].as_f64().unwrap()
            && max_bytes as u64 <= gate["max_allocation_bytes"].as_u64().unwrap();
        results.push(serde_json::json!({"name":gate["name"],"samples":100,"median_ms":times[49],"p95_ms":p95,
            "max_allocation_bytes":max_bytes,"max_allocation_requests":max_calls,"canonical_wire_bytes":wire_bytes,
            "normalized_relations":p.relations.len(),"normalized_expressions":p.expressions.len(),"passed":passed}));
    }
    let rustc = std::process::Command::new("rustc")
        .arg("--version")
        .output()
        .unwrap();
    let passed = results.iter().all(|r| r["passed"] == true);
    println!("{}",serde_json::to_string_pretty(&serde_json::json!({"version":1,"gates":gates,"rustc":String::from_utf8(rustc.stdout).unwrap().trim(),
        "target_arch":std::env::consts::ARCH,"target_os":std::env::consts::OS,"results":results,"passed":passed,
        "coverage":"Binding latency and total requested allocation bytes. No geometry execution, GPU admission, cold compilation or peak RSS claim."})).unwrap());
    if !passed {
        std::process::exit(1);
    }
}
