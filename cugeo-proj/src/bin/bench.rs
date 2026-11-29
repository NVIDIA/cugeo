// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_proj::Plan;
use std::env;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let corpus = env::args()
        .nth(1)
        .unwrap_or_else(|| "representative".into());
    let count: usize = env::args()
        .nth(2)
        .unwrap_or_else(|| "1000000".into())
        .parse()
        .expect("integer count");
    let mut lon = Vec::with_capacity(count);
    let mut lat = Vec::with_capacity(count);
    for i in 0..count {
        let u = (i as f64 + 0.5) / (count.max(1) as f64);
        if corpus == "representative" {
            lon.push(0.25 + 5.5 * u);
            lat.push(
                2.0 + 78.0
                    * ((i.wrapping_mul(2654435761) % count.max(1)) as f64 / count.max(1) as f64),
            );
        } else if corpus == "adversarial" {
            let ls = [0.0, 3.0, 6.0, f64::NAN, 540.0];
            let ps = [0.0, 84.0, f64::INFINITY, -1.0, 45.0];
            lon.push(ls[i % ls.len()]);
            lat.push(ps[(i / ls.len()) % ps.len()]);
        } else {
            panic!("corpus must be representative or adversarial");
        }
    }
    let planning = Instant::now();
    let plan = Plan::from_epsg(4326, 32631, None).expect("plan");
    let planning_ns = planning.elapsed().as_nanos();
    let start = Instant::now();
    let result = black_box(
        plan.transform_slices(black_box(&lon), black_box(&lat), None)
            .expect("execute"),
    );
    let elapsed = start.elapsed();
    let ok = result.2.iter().filter(|s| **s as u8 == 0).count();
    println!("{{\"schema\":\"cugeo.proj.benchmark.v1\",\"corpus\":\"{corpus}\",\"count\":{count},\"layout\":\"soa-contiguous\",\"residency\":\"host\",\"planning_ns\":{planning_ns},\"execution_ns\":{},\"transfers_ns\":0,\"ok_rows\":{ok}}}",elapsed.as_nanos());
}
