// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{
    binder::{bind, BindingOutcome},
    diagnostic::{Diagnostic, DiagnosticCode as Code},
    dto::*,
    plan::*,
};
use serde::{de::DeserializeOwned, Serialize};
use sha2::{Digest, Sha256};
use std::io::{self, Write};

struct LimitedWriter {
    used: usize,
    limit: usize,
}
impl Write for LimitedWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.used = self.used.saturating_add(bytes.len());
        if self.used > self.limit {
            return Err(io::Error::other("wire byte limit"));
        }
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
pub(crate) fn check_size(
    value: &impl Serialize,
    limits: &CompilerLimits,
) -> Result<(), Diagnostic> {
    measured_size(value, limits.wire_bytes).map(|_| ())
}
pub(crate) fn measured_size(value: &impl Serialize, limit: usize) -> Result<usize, Diagnostic> {
    let mut writer = LimitedWriter { used: 0, limit };
    serde_json::to_writer(&mut writer, value).map_err(|_| {
        Diagnostic::new(Code::LimitExceeded, "wire", "serialized declaration bytes")
    })?;
    Ok(writer.used)
}
pub(crate) fn fingerprint(schema: &SchemaSnapshot, env: &SemanticEnvironment) -> String {
    let bytes = serde_json::to_vec(&(schema, env)).expect("finite DTO");
    format!("{:x}", Sha256::digest(bytes))
}
fn decode<T: DeserializeOwned>(bytes: &[u8], limits: &CompilerLimits) -> Result<T, Diagnostic> {
    if bytes.len() > limits.wire_bytes {
        return Err(Diagnostic::new(Code::LimitExceeded, "wire", "input bytes"));
    }
    // Bound JSON nesting before serde allocates or recurses. Escaped quotes and
    // braces inside strings are ignored. Serde still owns complete syntax checks.
    let (mut depth, mut quoted, mut escaped) = (0usize, false, false);
    for &b in bytes {
        if quoted {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                quoted = false;
            }
        } else {
            match b {
                b'"' => quoted = true,
                b'{' | b'[' => {
                    depth += 1;
                    if depth > limits.depth {
                        return Err(Diagnostic::new(Code::LimitExceeded, "wire", "JSON nesting"));
                    }
                }
                b'}' | b']' => depth = depth.saturating_sub(1),
                _ => (),
            }
        }
    }
    serde_json::from_slice(bytes).map_err(|e| Diagnostic::new(Code::InvalidWire, "wire", e))
}

/// Decode untrusted normalized JSON and bind with the same limits as in-memory DTOs.
pub fn bind_json(
    bytes: &[u8],
    schema: &SchemaSnapshot,
    env: &SemanticEnvironment,
    limits: &CompilerLimits,
) -> BindingOutcome {
    match decode(bytes, limits) {
        Ok(plan) => bind(&plan, schema, env, limits),
        Err(error) => BindingOutcome::Invalid {
            diagnostics: vec![error],
        },
    }
}
/// Rebind original intent and compare every derived fact. Fingerprints never
/// authorize accepting cached types, guards, scopes or requirements on trust.
pub fn restore(
    wire: &CachedPlan,
    schema: &SchemaSnapshot,
    env: &SemanticEnvironment,
    limits: &CompilerLimits,
) -> BindingOutcome {
    let invalid = |error| BindingOutcome::Invalid {
        diagnostics: vec![error],
    };
    if let Err(e) = check_size(wire, limits) {
        return invalid(e);
    }
    if let Err(e) = check_size(&(schema, env), limits) {
        return invalid(e);
    }
    if wire.schema_digest != crate::plan_schema_digest()
        || wire.catalog_digest != env.catalog_digest
        || wire.profile != env.profile
        || wire.profile_digest != env.profile_digest
    {
        return invalid(Diagnostic::new(
            Code::UnsupportedVersion,
            "cache",
            "wire or contract content identity",
        ));
    }
    if wire.declaration_fingerprint != fingerprint(schema, env) {
        return invalid(Diagnostic::new(
            Code::CachedPlanMismatch,
            "cache",
            "declaration/environment fingerprint",
        ));
    }
    match bind(&wire.normalized, schema, env, limits) {
        BindingOutcome::Bound { plan, trace } => {
            if plan.graph() != &wire.graph {
                invalid(Diagnostic::new(
                    Code::CachedPlanMismatch,
                    "cache",
                    "recomputed graph differs",
                ))
            } else {
                BindingOutcome::Bound { plan, trace }
            }
        }
        outcome => outcome,
    }
}
pub fn restore_json(
    bytes: &[u8],
    schema: &SchemaSnapshot,
    env: &SemanticEnvironment,
    limits: &CompilerLimits,
) -> BindingOutcome {
    match decode(bytes, limits) {
        Ok(wire) => restore(&wire, schema, env, limits),
        Err(error) => BindingOutcome::Invalid {
            diagnostics: vec![error],
        },
    }
}
