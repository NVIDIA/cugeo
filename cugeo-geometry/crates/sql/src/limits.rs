// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Result, SqlCode, SqlDiagnostic};
use cugeo_geometry_plan::CompilerLimits;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SqlLimits {
    pub sql_bytes: usize,
    pub tokens: usize,
    pub operators: usize,
    pub nesting: usize,
    pub ast_nodes: usize,
    pub compiler: CompilerLimits,
}
// Byte, token and node limits only bound work proportional to the SQL text,
// so the defaults sit far above any realistic statement (large IN lists and
// WKT literals included). nesting and operators stay tight: they bound
// recursion depth (parenthesized nesting, and unary/postfix chains such as
// `x IS NULL IS NULL ...` or `x::int::int ...` that lexical nesting does not
// see), and so the parser and binder stack.
impl Default for SqlLimits {
    fn default() -> Self {
        Self {
            sql_bytes: 64 * 1024 * 1024,
            tokens: 8 * 1024 * 1024,
            operators: 256,
            nesting: 64,
            ast_nodes: 8 * 1024 * 1024,
            compiler: CompilerLimits::default(),
        }
    }
}
pub(crate) fn preflight(sql: &str, limits: &SqlLimits) -> Result<()> {
    let error = |i, detail| SqlDiagnostic::new(SqlCode::LimitExceeded, i as i32, "SQL", detail);
    if sql.len() > limits.sql_bytes || sql.contains('\0') {
        return Err(error(0, "SQL byte limit or NUL"));
    }
    // This lexer only accounts for resources; PostgreSQL owns syntax and spelling.
    let b = sql.as_bytes();
    let (mut i, mut tokens, mut ops, mut depth) = (0, 0, 0, 0usize);
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b[i..].starts_with(b"--") {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b[i..].starts_with(b"/*") {
            let mut comments = 1;
            i += 2;
            while i < b.len() && comments > 0 {
                if b[i..].starts_with(b"/*") {
                    comments += 1;
                    i += 2;
                    if comments > limits.nesting {
                        return Err(error(i, "comment nesting"));
                    }
                } else if b[i..].starts_with(b"*/") {
                    comments -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        tokens += 1;
        if tokens > limits.tokens {
            return Err(error(i, "token count"));
        }
        if b[i] == b'\'' || b[i] == b'"' {
            let quote = b[i];
            let escapes = quote == b'\''
                && i > 0
                && matches!(b[i - 1], b'e' | b'E')
                && (i < 2 || !b[i - 2].is_ascii_alphanumeric());
            i += 1;
            while i < b.len() {
                if escapes && b[i] == b'\\' {
                    i = (i + 2).min(b.len());
                } else if b[i] == quote {
                    i += 1;
                    if i < b.len() && b[i] == quote {
                        i += 1;
                    } else {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if b[i] == b'$' {
            let mut j = i + 1;
            if j < b.len() && !b[j].is_ascii_digit() {
                while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
                    j += 1;
                }
                if j < b.len() && b[j] == b'$' {
                    let delimiter = &b[i..=j];
                    let rest = &b[j + 1..];
                    i = rest
                        .windows(delimiter.len())
                        .position(|w| w == delimiter)
                        .map(|n| j + 1 + n + delimiter.len())
                        .unwrap_or(b.len());
                    continue;
                }
            }
        }
        if b[i].is_ascii_alphabetic() || b[i] == b'_' || b[i] >= 128 {
            let start = i;
            i += 1;
            while i < b.len()
                && (b[i].is_ascii_alphanumeric() || matches!(b[i], b'_' | b'$') || b[i] >= 128)
            {
                i += 1;
            }
            let word = &b[start..i];
            if [
                b"and".as_slice(),
                b"or",
                b"not",
                b"case",
                b"when",
                b"is",
                b"collate",
                b"select",
                b"join",
            ]
            .iter()
            .any(|w| word.eq_ignore_ascii_case(w))
            {
                ops += 1;
            }
        } else {
            match b[i] {
                b'(' | b'[' => {
                    depth += 1;
                    if depth > limits.nesting {
                        return Err(error(i, "lexical nesting"));
                    }
                }
                b')' | b']' => depth = depth.saturating_sub(1),
                b':' | b'=' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'%' | b'^' | b'~'
                | b'!' | b'@' | b'#' | b'&' | b'|' => ops += 1,
                _ => (),
            }
            i += 1;
        }
        if ops > limits.operators {
            return Err(error(i, "operator/structural complexity"));
        }
    }
    Ok(())
}
