// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The C binding links into engine processes as a static library:
//!
//! - its resolved normal dependency graph (`cargo tree -e normal`, with the
//!   crate's own default features) holds no CUDA runtime, SQL frontend or
//!   async I/O package;
//! - every header it ships includes only standard library headers and
//!   sibling `cugeo/geometry/` headers, with no `.` or `..` path component: a C
//!   header (`.h`) the C standard library's, a C++ header (`.hpp` and the
//!   other C++ suffixes) the C++ standard library's as well;
//! - its Rust sources pull in no file from outside the crate through
//!   `include!`, `include_str!`, `include_bytes!` or `#[path]`, except a file
//!   its own build script writes into `OUT_DIR` and, in `build.rs` only, the
//!   build-script helpers in `BUILD_HELPERS`, which run at build time and link
//!   into nothing;
//! - every Rust source and header stays within `FAIL_LINES` lines.
use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

const ROOT: &str = env!("CARGO_MANIFEST_DIR");
const FAIL_LINES: usize = 1500;
/// The files outside the crate that `build.rs` may include, relative to the
/// crate root.
const BUILD_HELPERS: &[&str] = &["../../tools/abi_build.rs"];
/// The C17 standard library headers.
const C_HEADERS: &[&str] = &[
    "assert.h",
    "complex.h",
    "ctype.h",
    "errno.h",
    "fenv.h",
    "float.h",
    "inttypes.h",
    "iso646.h",
    "limits.h",
    "locale.h",
    "math.h",
    "setjmp.h",
    "signal.h",
    "stdalign.h",
    "stdarg.h",
    "stdatomic.h",
    "stdbool.h",
    "stddef.h",
    "stdint.h",
    "stdio.h",
    "stdlib.h",
    "stdnoreturn.h",
    "string.h",
    "tgmath.h",
    "threads.h",
    "time.h",
    "uchar.h",
    "wchar.h",
    "wctype.h",
];
/// The C++17 standard library headers, including the `<cxxx>` C wrappers.
const CXX_HEADERS: &[&str] = &[
    "algorithm",
    "any",
    "array",
    "atomic",
    "bitset",
    "cassert",
    "cctype",
    "cerrno",
    "cfenv",
    "cfloat",
    "charconv",
    "chrono",
    "cinttypes",
    "climits",
    "clocale",
    "cmath",
    "complex",
    "condition_variable",
    "csetjmp",
    "csignal",
    "cstdarg",
    "cstddef",
    "cstdint",
    "cstdio",
    "cstdlib",
    "cstring",
    "ctime",
    "cuchar",
    "cwchar",
    "cwctype",
    "deque",
    "exception",
    "execution",
    "filesystem",
    "forward_list",
    "fstream",
    "functional",
    "future",
    "initializer_list",
    "iomanip",
    "ios",
    "iosfwd",
    "iostream",
    "istream",
    "iterator",
    "limits",
    "list",
    "locale",
    "map",
    "memory",
    "memory_resource",
    "mutex",
    "new",
    "numeric",
    "optional",
    "ostream",
    "queue",
    "random",
    "ratio",
    "regex",
    "scoped_allocator",
    "set",
    "shared_mutex",
    "sstream",
    "stack",
    "stdexcept",
    "streambuf",
    "string",
    "string_view",
    "system_error",
    "thread",
    "tuple",
    "type_traits",
    "typeindex",
    "typeinfo",
    "unordered_map",
    "unordered_set",
    "utility",
    "valarray",
    "variant",
    "vector",
];
const HEADER_SUFFIXES: &[&str] = &["h", "hh", "hpp", "hxx", "inc", "inl", "ipp", "cuh"];
const CXX_SUFFIXES: &[&str] = &["hh", "hpp", "hxx", "ipp"];
const FORBIDDEN_PACKAGES: &[&str] = &[
    "cugeo-geometry-cuda",
    "cugeo-geometry-sql",
    "libloading",
    "tokio",
    "tokio-postgres",
    "futures-util",
];

fn manifest() -> toml::Table {
    toml::from_str(&std::fs::read_to_string(Path::new(ROOT).join("Cargo.toml")).unwrap()).unwrap()
}

fn names(table: Option<&toml::Value>) -> BTreeSet<String> {
    table
        .and_then(toml::Value::as_table)
        .map(|t| t.keys().cloned().collect())
        .unwrap_or_default()
}

/// Every file under `root`, skipping `target` and hidden directories.
fn files(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy();
            if path.is_dir() {
                if name != "target" && !name.starts_with('.') {
                    pending.push(path);
                }
            } else {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

fn has_suffix(path: &Path, suffixes: &[&str]) -> bool {
    path.extension()
        .is_some_and(|e| suffixes.contains(&e.to_string_lossy().as_ref()))
}

/// Every header the crate ships: all files under `include/` and every file
/// with a header suffix anywhere in the crate.
fn headers(root: &Path) -> Vec<PathBuf> {
    let include = root.join("include");
    files(root)
        .into_iter()
        .filter(|p| p.starts_with(&include) || has_suffix(p, HEADER_SUFFIXES))
        .collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Lex {
    Code,
    Literal,
    Comment,
}

/// The lexical class of each byte of `text`: `//` and `/* */` comments,
/// string literals (plain, byte, raw with any number of `#`) and character
/// literals, else code. A `'` that opens no character literal is a lifetime.
/// A comment marker inside a literal and a quote inside a comment or raw
/// string open nothing. `/* */` comments nest when `nested` (Rust) and end at
/// the first `*/` otherwise (C).
fn lex(text: &str, nested: bool) -> Vec<Lex> {
    let bytes = text.as_bytes();
    let mut class = vec![Lex::Code; bytes.len()];
    let mut i = 0;
    while i < bytes.len() {
        let after_identifier = i > 0
            && (bytes[i - 1].is_ascii_alphanumeric()
                || bytes[i - 1] >= 0x80
                || bytes[i - 1] == b'_');
        let (end, kind) = match (bytes[i], bytes.get(i + 1)) {
            (b'/', Some(b'/')) => (
                bytes[i..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .map_or(bytes.len(), |n| i + n),
                Lex::Comment,
            ),
            (b'/', Some(b'*')) => {
                let (mut j, mut depth) = (i + 2, 1);
                while j < bytes.len() && depth > 0 {
                    match &bytes[j..(j + 2).min(bytes.len())] {
                        b"*/" => (depth, j) = (depth - 1, j + 2),
                        b"/*" if nested => (depth, j) = (depth + 1, j + 2),
                        _ => j += 1,
                    }
                }
                (j.min(bytes.len()), Lex::Comment)
            }
            (b'b' | b'r', _) if !after_identifier && raw_string_end(bytes, i).is_some() => {
                (raw_string_end(bytes, i).unwrap(), Lex::Literal)
            }
            (b'"', _) => {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] != b'"' {
                    j += if bytes[j] == b'\\' { 2 } else { 1 };
                }
                ((j + 1).min(bytes.len()), Lex::Literal)
            }
            (b'\'', _) => {
                let body = i + 1;
                let close = if bytes.get(body) == Some(&b'\\') {
                    text.get(body + 2..)
                        .and_then(|t| t.find('\''))
                        .map(|n| body + 2 + n)
                } else {
                    let width = text
                        .get(body..)
                        .and_then(|t| t.chars().next())
                        .map_or(0, char::len_utf8);
                    (width > 0 && bytes.get(body + width) == Some(&b'\'')).then_some(body + width)
                };
                close.map_or((i + 1, Lex::Code), |c| (c + 1, Lex::Literal))
            }
            _ => (i + 1, Lex::Code),
        };
        class[i..end].fill(kind);
        i = end;
    }
    class
}

/// The end of the raw string (`r"…"`, `r#"…"#`, `br#"…"#`) that starts at
/// `start`, or `None` when none starts there.
fn raw_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start + usize::from(bytes[start] == b'b');
    if bytes.get(i) != Some(&b'r') {
        return None;
    }
    i += 1;
    let hashes = bytes[i..].iter().take_while(|&&b| b == b'#').count();
    i += hashes;
    if bytes.get(i) != Some(&b'"') {
        return None;
    }
    let mut closing = vec![b'"'];
    closing.resize(hashes + 1, b'#');
    let body = &bytes[i + 1..];
    Some(
        body.windows(closing.len())
            .position(|w| w == closing)
            .map_or(bytes.len(), |n| i + 1 + n + closing.len()),
    )
}

/// `text` with `//` and `/* */` comments replaced by one space and their
/// newlines; see `lex` for `nested`.
fn without_comments(text: &str, nested: bool) -> String {
    let class = lex(text, nested);
    let mut out = Vec::with_capacity(text.len());
    for (i, &byte) in text.as_bytes().iter().enumerate() {
        if class[i] != Lex::Comment {
            out.push(byte);
        } else {
            if i == 0 || class[i - 1] != Lex::Comment {
                out.push(b' ');
            }
            if byte == b'\n' {
                out.push(b'\n');
            }
        }
    }
    String::from_utf8(out).unwrap()
}

/// The target of every `#include` directive outside comments, with any
/// spaces or tabs before and after `#`.
fn include_directives(text: &str) -> Vec<String> {
    without_comments(text, false)
        .lines()
        .filter_map(|line| {
            let blank = |c: char| c == ' ' || c == '\t';
            let rest = line.trim_start_matches(blank).strip_prefix('#')?;
            let rest = rest.trim_start_matches(blank).strip_prefix("include")?;
            let rest = rest.trim_start_matches(blank);
            let close = match rest.chars().next()? {
                '<' => '>',
                '"' => '"',
                _ => return Some(rest.to_string()),
            };
            let body = &rest[1..];
            Some(body[..body.find(close).unwrap_or(body.len())].to_string())
        })
        .collect()
}

fn header_violations(include_root: &Path, header: &Path, text: &str) -> Vec<String> {
    include_directives(text)
        .into_iter()
        .filter(|name| {
            let sibling = name
                .strip_prefix("cugeo/geometry/")
                .is_some_and(|relative| {
                    Path::new(relative)
                        .components()
                        .all(|c| matches!(c, Component::Normal(_)))
                        && include_root.join(name).is_file()
                });
            let standard = C_HEADERS.contains(&name.as_str())
                || (has_suffix(header, CXX_SUFFIXES) && CXX_HEADERS.contains(&name.as_str()));
            !(standard || sibling)
        })
        .map(|name| format!("{}: includes {name}", header.display()))
        .collect()
}

/// `path` with `.` and `..` resolved lexically, so a path that climbs out of
/// a directory is seen to do so whether or not its target exists.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

/// The string literal at the start of `text` after spaces, or `None` when the
/// argument is not a plain literal.
fn leading_literal(text: &str) -> Option<&str> {
    let body = text.trim_start().strip_prefix('"')?;
    Some(&body[..body.find('"')?])
}

fn rust_violations(crate_root: &Path, source: &Path, text: &str) -> Vec<String> {
    let code = without_comments(text, true);
    let literal: Vec<bool> = lex(&code, true)
        .iter()
        .map(|&c| c == Lex::Literal)
        .collect();
    let identifier = |c: char| c.is_alphanumeric() || c == '_';
    let mut targets = Vec::new();
    for (start, _) in code.match_indices("include") {
        if literal[start] || code[..start].ends_with(identifier) {
            continue;
        }
        let rest = &code[start + "include".len()..];
        let rest = rest
            .strip_prefix("_str")
            .or_else(|| rest.strip_prefix("_bytes"))
            .unwrap_or(rest);
        let Some(arguments) = rest
            .trim_start()
            .strip_prefix('!')
            .and_then(|r| r.trim_start().strip_prefix('('))
        else {
            continue;
        };
        if let Some(operands) = arguments
            .trim_start()
            .strip_prefix("concat!(env!(\"OUT_DIR\"),")
        {
            if let Some(name) = leading_literal(operands) {
                let after = &operands.trim_start()[name.len() + 2..];
                if name.starts_with('/')
                    && !name.contains("..")
                    && !name.contains('\\')
                    && after.trim_start().starts_with(')')
                {
                    continue;
                }
            }
        }
        targets.push(leading_literal(arguments));
    }
    for (start, _) in code.match_indices("path") {
        if literal[start]
            || code[..start].ends_with(identifier)
            || code[start + 4..].starts_with(identifier)
        {
            continue;
        }
        if let Some(value) = code[start + 4..].trim_start().strip_prefix('=') {
            if value.trim_start().starts_with('"') {
                targets.push(leading_literal(value));
            }
        }
    }
    let directory = source.parent().unwrap();
    let helpers: Vec<PathBuf> = if source == crate_root.join("build.rs") {
        BUILD_HELPERS
            .iter()
            .map(|helper| normalize(&crate_root.join(helper)))
            .collect()
    } else {
        Vec::new()
    };
    targets
        .into_iter()
        .filter(|target| {
            target.is_none_or(|t| {
                let path = normalize(&directory.join(t));
                !path.starts_with(crate_root) && !helpers.contains(&path)
            })
        })
        .map(|target| match target {
            Some(t) => format!("{}: pulls in {t} from outside the crate", source.display()),
            None => format!(
                "{}: pulls in a source through a non-literal path",
                source.display()
            ),
        })
        .collect()
}

fn budget_violation(path: &Path, text: &str) -> Option<String> {
    let lines = text.lines().count();
    (lines > FAIL_LINES).then(|| format!("{}: {lines} lines > {FAIL_LINES}", path.display()))
}

/// The packages in the resolved normal dependency closure of the package
/// `manifest` names, with its default features, and the forbidden ones among
/// them.
fn forbidden_packages(manifest: &Path, locked: bool) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut command = Command::new(env!("CARGO"));
    command.args([
        "tree",
        "--offline",
        "-e",
        "normal",
        "--prefix",
        "none",
        "--format",
        "{p}",
    ]);
    command.arg("--manifest-path").arg(manifest);
    if locked {
        command.arg("--locked");
    }
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "cargo tree: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let packages: BTreeSet<String> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .filter_map(|line| line.split_whitespace().next().map(str::to_string))
        .collect();
    let forbidden = packages
        .iter()
        .filter(|p| FORBIDDEN_PACKAGES.contains(&p.as_str()))
        .cloned()
        .collect();
    (packages, forbidden)
}

/// A fresh, empty directory for one test under Cargo's per-target tmpdir.
fn scratch(name: &str) -> PathBuf {
    let directory =
        Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("cugeo-geometry-execution-c-{name}"));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    directory
}

#[test]
fn direct_dependencies_are_metadata_only() {
    let cargo = manifest();
    let dependencies = cargo["dependencies"].as_table().unwrap();
    assert_eq!(
        names(cargo.get("dependencies")),
        BTreeSet::from([
            "cugeo-geometry-execution".into(),
            "cugeo-geometry-plan".into()
        ])
    );
    let execution = dependencies["cugeo-geometry-execution"].as_table().unwrap();
    assert_eq!(
        execution
            .get("default-features")
            .and_then(toml::Value::as_bool),
        Some(false)
    );
    assert!(execution.get("features").is_none());
    assert!(cargo.get("build-dependencies").is_none());
    assert!(cargo.get("target").is_none());
    assert!(
        names(cargo.get("dev-dependencies")).is_subset(&BTreeSet::from([
            "cugeo-geometry-sql".into(),
            "serde_json".into(),
            "toml".into()
        ]))
    );
}

#[test]
fn resolved_dependencies_exclude_the_runtime() {
    let (packages, forbidden) = forbidden_packages(&Path::new(ROOT).join("Cargo.toml"), true);
    assert!(
        packages.contains("cugeo-geometry-plan") && packages.contains("cugeo-geometry-execution")
    );
    assert!(forbidden.is_empty(), "{forbidden:?}");
}

#[test]
fn feature_forwarding_to_the_runtime_is_rejected() {
    let repo = Path::new(ROOT).join("../..");
    let directory = scratch("feature-forwarding");
    std::fs::create_dir(directory.join("src")).unwrap();
    std::fs::write(directory.join("src/lib.rs"), "").unwrap();
    std::fs::copy(repo.join("Cargo.lock"), directory.join("Cargo.lock")).unwrap();
    let base = format!(
        "[package]\nname = \"mutant\"\nversion = \"0.0.0\"\nedition = \"2021\"\n\
         [workspace]\n[dependencies]\n\
         cugeo-geometry-plan = {{ path = {:?} }}\n\
         cugeo-geometry-execution = {{ path = {:?}, default-features = false }}\n",
        repo.join("crates/plan"),
        repo.join("crates/execution"),
    );
    let manifest = directory.join("Cargo.toml");
    std::fs::write(&manifest, &base).unwrap();
    assert!(forbidden_packages(&manifest, false).1.is_empty());
    std::fs::write(
        &manifest,
        format!("{base}[features]\ndefault = [\"cugeo-geometry-execution/cudf-request\"]\n"),
    )
    .unwrap();
    let (_, forbidden) = forbidden_packages(&manifest, false);
    assert!(forbidden.contains("cugeo-geometry-cuda") && forbidden.contains("libloading"));
}

#[test]
fn shipped_headers_include_only_standard_and_sibling_headers() {
    let root = Path::new(ROOT);
    let shipped = headers(root);
    assert!(shipped
        .iter()
        .any(|p| p.ends_with("include/cugeo/geometry/fragment.h")));
    for header in shipped {
        let text = std::fs::read_to_string(&header).unwrap();
        let violations = header_violations(&root.join("include"), &header, &text);
        assert!(violations.is_empty(), "{violations:?}");
    }
}

#[test]
fn header_rules_reject_mutations() {
    let include = Path::new(ROOT).join("include");
    let header = include.join("cugeo/geometry/fragment.h");
    let original = std::fs::read_to_string(&header).unwrap();
    let check = |text: &str| header_violations(&include, &header, text);
    assert!(check(&original).is_empty());
    assert!(check(&format!("{original}/* #include <cudf/types.hpp> */\n")).is_empty());
    assert!(check(&format!("{original}// #include <cudf/types.hpp>\n")).is_empty());
    assert!(check(&format!(
        "{original}#include <stdint.h> /* fixed width */\n"
    ))
    .is_empty());
    assert!(check(&format!("{original}#include <stdbool.h>\n")).is_empty());
    let cxx = include.join("cugeo/geometry/fragment.hpp");
    for allowed in [
        "<memory>",
        "<stdexcept>",
        "<cstdint>",
        "<cugeo/geometry/fragment.h>",
    ] {
        let text = format!("#pragma once\n#include {allowed}\n");
        assert!(
            header_violations(&include, &cxx, &text).is_empty(),
            "{allowed}"
        );
    }
    for refused in [
        "<cuda_runtime.h>",
        "<rmm/mr/device_memory_resource.hpp>",
        "<boost/any.hpp>",
    ] {
        let text = format!("#pragma once\n#include {refused}\n");
        assert_eq!(
            header_violations(&include, &cxx, &text).len(),
            1,
            "{refused}"
        );
    }
    for mutation in [
        "#include <memory>",
        "#include <cstdint>",
        "#include <cudf/types.hpp>",
        "# include <cudf/types.hpp>",
        "#  include <velox/type/Type.h>",
        "\t#\tinclude <rmm/device_buffer.hpp>",
        "/* note */ #include <cuda_runtime_api.h>",
        "#include \"cudf/types.hpp\"",
        "#include <cugeo/geometry/../../../../../backends/velox/include/cugeo/geometry/velox/runtime/resource.h>",
        "#include <cugeo/geometry/./fragment.h>",
        "#include <cugeo/geometry/missing.h>",
        "#include <cugeo/fragment.h>",
        "#include SPATIAL_HEADER",
    ] {
        assert_eq!(
            check(&format!("{original}{mutation}\n")).len(),
            1,
            "{mutation}"
        );
    }
}

#[test]
fn headers_outside_include_cugeo_are_scanned() {
    let root = scratch("nested-headers");
    for (relative, text) in [
        ("include/cugeo/geometry/fragment.h", "#include <stdint.h>\n"),
        (
            "include/cugeo/geometry/detail/x.h",
            "#include <cudf/types.hpp>\n",
        ),
        ("include/other/y.h", "#include <velox/type/Type.h>\n"),
        ("src/z.hpp", "#include <rmm/device_buffer.hpp>\n"),
    ] {
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }
    let violations: Vec<String> = headers(&root)
        .iter()
        .flat_map(|h| {
            header_violations(
                &root.join("include"),
                h,
                &std::fs::read_to_string(h).unwrap(),
            )
        })
        .collect();
    assert_eq!(violations.len(), 3, "{violations:?}");
}

#[test]
fn rust_sources_stay_in_the_crate() {
    let root = Path::new(ROOT);
    for source in files(root).into_iter().filter(|p| has_suffix(p, &["rs"])) {
        let text = std::fs::read_to_string(&source).unwrap();
        let violations = rust_violations(root, &source, &text);
        assert!(violations.is_empty(), "{violations:?}");
    }
}

#[test]
fn rust_rules_reject_out_of_tree_sources() {
    let root = Path::new(ROOT);
    let source = root.join("src/lib.rs");
    let original = std::fs::read_to_string(&source).unwrap();
    let check = |text: &str| rust_violations(root, &source, text);
    assert!(check(&original).is_empty());
    assert!(check(&format!(
        "{original}const R: &str = include_str!(\"../README.md\");\n"
    ))
    .is_empty());
    assert!(check(&format!(
        "{original}// include!(\"../../plan/src/x.rs\");\n"
    ))
    .is_empty());
    assert!(check(&format!(
        "{original}include!(concat!(env!(\"OUT_DIR\"), \"/fragment_layout.rs\"));\n"
    ))
    .is_empty());
    assert!(check(&format!(
        "{original}fn f<'a>(x: &'a str) -> &'a str {{ x }}\ninclude!(\"x.rs\");\n"
    ))
    .is_empty());
    for accepted in [
        "/* outer /* inner */ include!(\"../../x.rs\"); */",
        "const S: &str = r#\"include!(\"../../x.rs\")\"#;",
        "const S: &[u8] = br\"include!(\\\"../../x.rs\\\")\";",
        "const S: &str = r#\"'\"#; include!(\"x.rs\");",
        "const S: &str = \"include!(\\\"../../x.rs\\\")\"; // '",
    ] {
        assert!(
            check(&format!("{original}{accepted}\n")).is_empty(),
            "{accepted}"
        );
    }
    let build = root.join("build.rs");
    let script = std::fs::read_to_string(&build).unwrap();
    assert!(rust_violations(root, &build, &script).is_empty());
    assert_eq!(
        rust_violations(
            root,
            &build,
            &format!("{script}include!(\"../../tools/other.rs\");\n")
        )
        .len(),
        1
    );
    for mutation in [
        "include!(\"../../../../crates/plan/src/x.rs\");",
        "include! ( \"../../plan/src/lib.rs\" );",
        "const R: &str = include_str!(\"../../plan/README.md\");",
        "const B: &[u8] = include_bytes!(\"/etc/hostname\");",
        "#[path = \"../../plan/src/lib.rs\"] mod plan;",
        "#[cfg_attr(test, path = \"../../plan/src/lib.rs\")] mod plan;",
        "include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../x.rs\"));",
        "include!(concat!(env!(\"OUT_DIR\"), \"/../../x.rs\"));",
        "include!(concat!(env!(\"OUT_DIR\"), \"/\", \"../outside.rs\"));",
        "include!(concat!(env!(\"OUT_DIR\"), \"/fake\\\")\", \"/../../outside.rs\"));",
        "include!(concat!(env!(\"OUT_DIR\"), \"/\\x2e\\x2e/outside.rs\"));",
        "include!(concat!(env!(\"OUT_DIR\"), \"/x.rs\", \"/y.rs\"));",
        "include!(\"../../../tools/abi_build.rs\");",
        "include!(concat!(env!(\"OUT_DIR\"), \"x.rs\"));",
        "include!(concat!(env!(\"OUT_DIR\"), \"-other/x.rs\"));",
        "const Q: char = '\"'; include!(\"../../plan/src/x.rs\");",
        "const Q: u8 = b'\"'; include!(\"../../plan/src/x.rs\");",
        "const Q: char = '\\\"'; include!(\"../../plan/src/x.rs\");",
        "const Q: char = '\\''; include!(\"../../plan/src/x.rs\");",
        "const Q: char = 'é'; include!(\"../../plan/src/x.rs\");",
        "const S: &str = r#\"\"'\"'\"#; include!(\"../../plan/src/x.rs\");",
        "const S: &[u8] = br#\"\"'\"'\"#; include!(\"../../plan/src/x.rs\");",
        "const S: &str = r\"'\"; include!(\"../../plan/src/x.rs\");",
        "/* outer /* inner */ \" */ include_str!(\"../../plan/README.md\");",
        "fn f<'a>(x: &str) {} // \"\ninclude!(\"../../plan/src/x.rs\");",
        "fn f<'a>(x: &'a str) {} /* \" */ include!(\"../../plan/src/x.rs\");",
    ] {
        assert_eq!(
            check(&format!("{original}{mutation}\n")).len(),
            1,
            "{mutation}"
        );
    }
}

#[test]
fn sources_stay_within_the_line_budget() {
    let root = Path::new(ROOT);
    let shipped = headers(root);
    for path in files(root)
        .into_iter()
        .filter(|p| has_suffix(p, &["rs"]) || shipped.contains(p))
    {
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(budget_violation(&path, &text), None);
    }
}

#[test]
fn line_budget_rejects_a_grown_source() {
    let source = Path::new(ROOT).join("src/fragment.rs");
    let original = std::fs::read_to_string(&source).unwrap();
    let padding = FAIL_LINES - original.lines().count();
    let at_limit = format!("{original}{}", "\n".repeat(padding));
    assert_eq!(budget_violation(&source, &at_limit), None);
    assert!(budget_violation(&source, &format!("{at_limit}// grown\n")).is_some());
}
