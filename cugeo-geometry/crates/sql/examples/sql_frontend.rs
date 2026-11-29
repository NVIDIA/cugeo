// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! JSON-lines qualification driver. Fixture construction is outside compile timing.
mod common;
mod scalar_policy;
use cugeo_geometry_sql::*;
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead, Write};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    sql: String,
    catalog: Option<SqlCatalog>,
}
fn main() {
    let catalog = common::catalog();
    let arg = std::env::args().nth(1);
    if arg.as_deref() == Some("policy") {
        println!("{}", scalar_policy::cases(&catalog));
        return;
    }
    if arg.as_deref() == Some("matrix") {
        let mut matrix = support_matrix();
        matrix
            .as_object_mut()
            .unwrap()
            .remove("canonical_catalog_digest");
        println!("{}", serde_json::to_string_pretty(&matrix).unwrap());
        return;
    }
    if arg.as_deref() == Some("catalog") {
        println!("{}", serde_json::to_string(&catalog).unwrap());
        return;
    }
    if arg.as_deref() == Some("bench") {
        bench(&catalog);
        return;
    }
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    loop {
        // Bounded framing; do not allocate an untrusted unbounded read_line.
        let mut bytes = vec![];
        let mut oversized = false;
        loop {
            let buf = input.fill_buf().unwrap();
            if buf.is_empty() {
                break;
            }
            let end = buf.iter().position(|b| *b == b'\n').map(|i| i + 1);
            let n = end.unwrap_or(buf.len());
            if bytes.len() + n <= 20 * 1024 * 1024 {
                bytes.extend_from_slice(&buf[..n]);
            } else {
                oversized = true;
            }
            input.consume(n);
            if end.is_some() {
                break;
            }
        }
        if bytes.is_empty() && !oversized {
            break;
        }
        let result = if oversized {
            json!({"status":"Invalid","error":"request size"})
        } else {
            match serde_json::from_slice::<Request>(&bytes) {
                Err(e) => json!({"status":"Invalid","error":e.to_string()}),
                Ok(r) => {
                    let c = r.catalog.as_ref().unwrap_or(&catalog);
                    match compile(&r.sql, c, &SqlLimits::default()) {
                        CompileOutcome::Compiled(v) => {
                            match reference::emit_compiled(&v, c, 4 * 1024 * 1024) {
                                Ok(sql) => {
                                    json!({"status":"Compiled","reference_sql":sql,"result":v.plan.graph().result,"result_columns":v.result_columns(),"parameters":v.declarations.parameters,"parameter_types":v.parameter_types(),"timings":v.timings,"nodes":v.plan.graph().relations.len()+v.plan.graph().expressions.len()})
                                }
                                Err(d) => json!({"status":"ReferenceUnsupported","diagnostic":d}),
                            }
                        }
                        CompileOutcome::NeedsBindings(d) => {
                            json!({"status":"NeedsBindings","diagnostic":d})
                        }
                        CompileOutcome::Invalid(d) => json!({"status":"Invalid","diagnostic":d}),
                    }
                }
            }
        };
        writeln!(output, "{result}").unwrap();
        output.flush().unwrap();
    }
}
fn distribution(mut values: Vec<f64>) -> serde_json::Value {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    json!({"median_ms":values[n/2],"p95_ms":values[(n*95).div_ceil(100)-1],"max_ms":values[n-1]})
}
fn bench(c: &SqlCatalog) {
    let grouped="SELECT z.id, count(*) FROM points p JOIN zones z ON ST_Intersects(p.geom,z.geom) GROUP BY z.id";
    let mixed="SELECT z.id, count(*), count(p.id), count(p.id)=count(*) AS complete FROM points p LEFT JOIN zones z ON ST_Intersects(p.geom,z.geom) AND p.n=z.n WHERE p.flag OR p.n IS NULL GROUP BY z.id HAVING count(*)<>0";
    let wide = format!(
        "SELECT {} FROM points p",
        (0..96)
            .map(|i| format!("p.n AS c{i}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let mut out = vec![];
    let mut cold = None;
    for (name, sql, gate) in [
        ("grouped", grouped, 3.),
        ("mixed", mixed, 5.),
        ("wide96", wide.as_str(), 20.),
    ] {
        let mut parse = vec![];
        let mut bind = vec![];
        let mut total = vec![];
        let mut nodes = 0;
        let mut normalized_nodes = 0;
        let mut size = 0;
        for i in 0..201 {
            let CompileOutcome::Compiled(v) = compile(sql, c, &SqlLimits::default()) else {
                panic!("benchmark compile failed: {sql}");
            };
            if i == 0 {
                if cold.is_none() {
                    cold = Some(v.timings.total_ms);
                }
                size = reference::emit_compiled(&v, c, 4 * 1024 * 1024)
                    .unwrap()
                    .len();
                nodes = v.plan.graph().relations.len() + v.plan.graph().expressions.len();
                let wire = v.plan.to_wire();
                normalized_nodes =
                    wire.normalized.relations.len() + wire.normalized.expressions.len();
                continue;
            }
            parse.push(v.timings.parse_ms);
            bind.push(v.timings.normalize_bind_ms);
            total.push(v.timings.total_ms);
        }
        let total = distribution(total);
        let passed = total["p95_ms"].as_f64().unwrap() <= gate;
        out.push(json!({"name":name,"sql":sql,"samples":200,"parse":distribution(parse),"normalize_bind":distribution(bind),"total":total,"p95_gate_ms":gate,"passed":passed,"bound_nodes":nodes,"normalized_nodes":normalized_nodes,"emitted_bytes":size}));
    }
    let passed = cold.unwrap() <= 100. && out.iter().all(|v| v["passed"] == true);
    println!(
        "{}",
        json!({"passed":passed,"first_compile_ms":cold,"first_compile_gate_ms":100,"cases":out})
    );
}
