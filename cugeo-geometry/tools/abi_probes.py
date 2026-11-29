# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The layout probes, layout tests and LP64 pins of a header set, which tools/abi_mirrors.py renders.

For a set and its `abi_model.Api`, `ProbeRenderer(spec, api)` renders `c_probe()`, a C program that
prints the compiler's size and alignment of every struct, the offset and size of every field,
anonymous members' fields included, and the value of every compared constant, and, where the set
configures `probe.struct_init`, checks each descriptor's static and automatic initializer;
`rust_test()`, the Rust test that compiles the probe with each compiler and language of the set and
compares its output with the Rust items, items only so that a test module can `include!` it, reading
the probe and the pins from the `OUT_DIR` its crate's build script writes them to; and `pins()`, a C
file whose `_Static_assert`s check the same numbers as libclang computes them. A set without a Rust mirror maps each struct and constant to its
Rust item in its probe configuration, or names a constant's prefix as encoded in Rust code;
`abi_model.GenerationError` names any struct or constant left unmapped and any mapped name the
headers do not declare.
"""
from __future__ import annotations

import os

from abi_model import Api, Constant, Field, GenerationError, HeaderSet, Record, Struct
from abi_rust import GENERATED, RustRenderer


def display(c_name: str) -> str:
    return c_name.removeprefix("struct ")


def leaf_fields(api: Api, struct: Struct) -> list[tuple[str, Field]]:
    """(designator, field) for every field, then the fields of each anonymous member."""
    found = []
    for member in struct.fields:
        found.append((member.name, member))
        if isinstance(member.ctype, Record) and member.ctype.c_name in api.anonymous:
            inner = api.anonymous[member.ctype.c_name]
            found += [(f"{member.name}.{designator}", Field(designator, nested.ctype, member.offset + nested.offset,
                                                             nested.size))
                      for designator, nested in leaf_fields(api, inner)]
    return found


def c_literal(constant: Constant) -> str:
    if constant.value == -2**63:
        return "(-9223372036854775807ll - 1)"
    if constant.value < -2**31:
        return f"{constant.value}ll"
    if constant.value < 0:
        return str(constant.value)
    if (constant.group is None and constant.rust.startswith("u")) or constant.value > 2**31 - 1:
        return f"{constant.value}ull"
    return str(constant.value)


class ProbeRenderer:
    def __init__(self, spec: HeaderSet, api: Api) -> None:
        self.spec = spec
        self.probe = spec.probe
        self.api = api
        if spec.rust is not None:
            rust = RustRenderer(spec, api)
            self.rust_types = {c_name: rust.names.types[c_name] for c_name in rust.names.types}
            self.rust_constants = {name: rust.names.constants[name] for name in rust.names.constants}
        else:
            self.rust_types, self.rust_constants = self.mapped()

    def mapped(self) -> tuple[dict[str, str], dict[str, str]]:
        names = self.probe.rust_names or {}
        missing = [s.c_name for s in self.api.structs if s.c_name not in names]
        if missing:
            raise GenerationError(f"{self.spec.name}: map each struct to its Rust item: {missing}")
        constants = self.probe.constants or {}
        unmapped = [c.name for c in self.api.constants
                    if c.name not in constants and not any(c.name.startswith(p) for p in self.probe.encoded)]
        if unmapped:
            raise GenerationError(f"{self.spec.name}: map each constant to its Rust item, or name its prefix "
                                  f"as encoded in Rust code: {unmapped}")
        stale = sorted(set(names) - {s.c_name for s in self.api.structs})
        stale += sorted(set(constants) - {c.name for c in self.api.constants})
        if stale:
            raise GenerationError(f"{self.spec.name}: mapped names the headers do not declare: {stale}")
        return names, constants

    def compared_constants(self) -> list[Constant]:
        return [constant for constant in self.api.constants if constant.name in self.rust_constants]

    def c_probe(self) -> str:
        init = self.probe.struct_init
        lines = [f"/* The C compiler's layout of {', '.join(self.spec.entry)}, printed for",
                 f" * {self.probe.test}, which compares it with the Rust items.",
                 *[f" * {line}" for line in GENERATED.splitlines()], " */",
                 *self.probe.prelude.rstrip("\n").splitlines(), "#include <stddef.h>", "#include <stdio.h>", "",
                 "#ifdef __cplusplus", "#define ABI_ALIGNOF(T) alignof(T)", "#else",
                 "#define ABI_ALIGNOF(T) offsetof(struct { char prefix; T value; }, value)", "#endif",
                 '#define LAYOUT(T, NAME) printf("S %s %zu %zu\\n", NAME, sizeof(T), (size_t)ABI_ALIGNOF(T))',
                 '#define FIELD(T, NAME, F) printf("F %s %s %zu %zu\\n", NAME, #F, offsetof(T, F), '
                 'sizeof(((T *)0)->F))',
                 '/* (C) * 0 - 1 is positive exactly when the promoted type of C is unsigned. */',
                 '#define CONSTANT(C) ((C) * 0 - 1 > 0 ? printf("C %s %llu\\n", #C, (unsigned long long)(C)) \\',
                 '                                    : printf("C %s %lld\\n", #C, (long long)(C)))']
        if init:
            lines += [f"#define CHECK_PREFIX(T, V) if ((V).struct_size != sizeof(T)) return 2",
                      "#define CHECK_ZERO(V, F) if (!abi_zero(&(V).F, sizeof((V).F))) return 2", "",
                      "static int abi_zero(const void *bytes, size_t size) {",
                      "    const unsigned char *byte = (const unsigned char *)bytes;",
                      "    size_t index;", "    for (index = 0; index < size; ++index) {",
                      "        if (byte[index] != 0) {", "            return 0;", "        }", "    }",
                      "    return 1;", "}"]
        if self.spec.name == "cugeo-geometry-cuda":
            lines += ['_Static_assert(_Generic(&cugeo_geometry_cuda_contract_digest, const char *(*)(void): 1, default: 0), "digest signature");',
                      '_Static_assert(_Generic(&cugeo_geometry_cuda_context_create, cugeo_geometry_cuda_status (*)(const char *, const cugeo_geometry_cuda_context_options *, cugeo_geometry_cuda_context **, cugeo_geometry_cuda_diagnostic *): 1, default: 0), "context signature");']
        if self.spec.name == "cugeo-geometry-cudf":
            lines += ["cugeo_geometry_cudf_status cugeo_geometry_cudf_get_build_identity(const uint8_t *, uint64_t, cugeo_geometry_cudf_build_identity_info *, cugeo_geometry_cudf_diagnostic *);"]
        lines += ["", "int main(void) {"]
        for struct in self.api.structs:
            name = display(struct.c_name)
            lines.append(f'    LAYOUT({struct.spelling}, "{name}");')
            for designator, _ in leaf_fields(self.api, struct):
                lines.append(f'    FIELD({struct.spelling}, "{name}", {designator});')
        for constant in self.compared_constants():
            lines.append(f"    CONSTANT({constant.name});")
        if self.spec.name == "cugeo-geometry-cuda":
            lines.append('    printf("C CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST %s\\n", CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST);')
        if self.spec.name == "cugeo-geometry-cudf":
            lines.append('    printf("C CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST %s\\n", CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST);')
        if init:
            for struct in self.api.structs:
                if not struct.descriptor():
                    continue
                lines += ["    {", f"        static {struct.spelling} abi_static = {init}({struct.spelling});",
                          f"        {struct.spelling} abi_automatic = {init}({struct.spelling});",
                          f"        CHECK_PREFIX({struct.spelling}, abi_static);",
                          f"        CHECK_PREFIX({struct.spelling}, abi_automatic);"]
                for member in struct.fields[1:]:
                    lines += [f"        CHECK_ZERO(abi_static, {member.name});",
                              f"        CHECK_ZERO(abi_automatic, {member.name});"]
                lines.append("    }")
        lines += ["    return 0;", "}"]
        return "\n".join(lines) + "\n"

    def rust_test(self) -> str:
        def from_crate(path: str) -> str:
            return os.path.relpath(path, self.probe.crate)

        layouts = []
        for struct in self.api.structs:
            layouts.append(f'    "{display(struct.c_name)}" => {self.rust_types[struct.c_name]} {{')
            layouts += [f'        "{designator}": {designator},' for designator, _ in leaf_fields(self.api, struct)]
            layouts.append("    }")
        constants = [f'    "{c.name}" => {self.rust_constants[c.name]},' for c in self.compared_constants()]
        variants = []
        for compiler, flags in self.probe.variants:
            quoted = ", ".join(f'"{flag}"' for flag in flags)
            line = f'    ("{compiler}", &[{quoted}]),'
            if len(line) <= 100:
                variants.append(line)
            else:
                variants += ["    (", f'        "{compiler}",', "        &[",
                             *[f'            "{flag}",' for flag in flags], "        ],", "    ),"]
        includes = [f'    "{from_crate(directory)}",' for directory in self.probe.include_dirs]
        if self.api.cuda_typedefs:
            stub = "".join(f"typedef {spelled.rstrip(' *')} *{name};\\n"
                           for name, spelled in self.api.cuda_typedefs.items())
            cuda = ["/// The CUDA handle types the headers use, for a probe built without the CUDA headers.",
                    f'const CUDA_HANDLE_TYPES: Option<&str> =', f'    Some("{stub}");']
        else:
            cuda = ["const CUDA_HANDLE_TYPES: Option<&str> = None;"]
        if self.probe.include_env:
            include_env = [f'const INCLUDE_OVERRIDE: Option<&str> = Some("{self.probe.include_env}");']
        else:
            include_env = ["const INCLUDE_OVERRIDE: Option<&str> = None;"]
        pins = f'Some(concat!(env!("OUT_DIR"), "/{self.spec.pins}"))' if self.spec.pins else "None"
        lines = [
            f"// {GENERATED}",
            *self.probe.rust_use,
            "use std::collections::BTreeMap;",
            "use std::fmt::Display;",
            "use std::mem::{align_of, offset_of, size_of};",
            "use std::path::{Path, PathBuf};",
            "use std::process::Command;",
            "",
            f'const PROBE: &str = concat!(env!("OUT_DIR"), "/{self.probe.source}");',
            f"const PINS: Option<&str> = {pins};",
            "const INCLUDES: &[&str] = &[",
            *includes,
            "];",
            *include_env,
            *cuda,
            "const VARIANTS: &[(&str, &[&str])] = &[",
            *variants,
            "];",
            "",
            RUST_HARNESS,
            "",
            "const LAYOUTS: &[(&str, usize)] = layouts! {",
            *layouts,
            "};",
            "",
            "const CONSTANTS: &[(&str, &(dyn Display + Sync))] = constants! {",
            *constants,
            "};",
            "",
            "fn rust_layout() -> BTreeMap<String, String> {",
            "    let layouts = LAYOUTS.iter().map(|(key, value)| (key.to_string(), value.to_string()));",
            "    let constants = CONSTANTS.iter().map(|(key, value)| (key.to_string(), value.to_string()));",
            "    layouts.chain(constants).collect()",
            "}",
        ]
        text = "\n".join(lines) + "\n"
        if self.spec.name == "cugeo-geometry-cuda":
            text = text.replace("    layouts.chain(constants).collect()", """    let mut values: BTreeMap<String, String> = layouts.chain(constants).collect();
    values.insert("C CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST".to_owned(),
        std::str::from_utf8(&CONTRACT_DIGEST[..64]).unwrap().to_owned());
    values""")
            text = text.replace("    let overridden = INCLUDE_OVERRIDE.and_then(std::env::var_os);", """    let overridden = INCLUDE_OVERRIDE.and_then(std::env::var_os);
    if overridden.is_none() {
        header_staging::stage_contract_digest(&crate_root.join("../.."), scratch);
        arguments.push(format!("-I{}", scratch.display()));
    }""")
        if self.spec.name == "cugeo-geometry-cudf":
            text = text.replace("    layouts.chain(constants).collect()", """    let mut values: BTreeMap<String, String> = layouts.chain(constants).collect();
    values.insert("C CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST".to_owned(),
        std::str::from_utf8(CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST).unwrap().to_owned());
    values""")
            sdk_root = from_crate("backends/cuda")
            text = text.replace("    let overridden = INCLUDE_OVERRIDE.and_then(std::env::var_os);", """    let overridden = INCLUDE_OVERRIDE.and_then(std::env::var_os);
    if overridden.is_none() {
        let root = crate_root.join("@SDK_ROOT@");
        let header = scratch.join("cugeo/geometry/cuda/contract_digest.h");
        let result = Command::new("cmake")
            .arg(format!("-DSOURCE_ROOT={}", root.display()))
            .arg(format!("-DOUTPUT_HEADER={}", header.display()))
            .arg("-P").arg(root.join("cmake/ContractDigest.cmake"))
            .output().expect("start contract digest helper");
        let protocol = String::from_utf8_lossy(&result.stderr);
        let digest = protocol.strip_prefix("CONTRACT_DIGEST=").and_then(|s| s.strip_suffix('\\n'));
        assert!(result.status.success() && result.stdout.is_empty() && header.is_file()
            && digest.is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))),
            "contract digest helper: {}",
            String::from_utf8_lossy(&result.stderr));
        let root = crate_root.join("../../backends/cudf");
        let header = scratch.join("cugeo/geometry/cudf/contract_digest.h");
        let status = Command::new("cmake")
            .arg(format!("-DSOURCE_ROOT={}", root.display()))
            .arg("-DCONTRACT=cugeo-geometry-cudf")
            .arg(format!("-DOUTPUT_HEADER={}", header.display()))
            .arg("-P").arg(crate_root.join("@SDK_ROOT@/cmake/ContractDigest.cmake"))
            .status().expect("start CUGEO_GEOMETRY_CUDF contract helper");
        assert!(status.success() && header.is_file(), "CUGEO_GEOMETRY_CUDF contract helper failed");
        arguments.push(format!("-I{}", scratch.display()));
    }""".replace("@SDK_ROOT@", sdk_root))
        return text

    def enumerations(self) -> str:
        """The C++ header of each enumeration's declared values, `<carrier>_values`, for membership checks."""
        lines = [f"// {GENERATED}", "// Every value each enumeration of "
                 f"{', '.join(self.spec.entry)} declares, named by its carrier typedef.", "#pragma once", "",
                 *[f'#include "{header}"' for header in self.spec.entry], "", "#include <array>", "",
                 "namespace cugeo::geometry::cudf::abi {"]
        for group, carrier in self.api.enumerations.items():
            members = self.api.enumerators(group)
            lines += ["", f"inline constexpr std::array<{carrier}, {len(members)}> {carrier}_values{{"]
            lines += [f"    {member.name}," for member in members]
            lines.append("};")
        return "\n".join(lines + ["", "}", ""])

    def pins(self) -> str:
        lines = [f"/* LP64 layout of {', '.join(self.spec.entry)}: the size and alignment of every public",
                 " * struct, the offset and size of every field and the value of every constant, as",
                 " * libclang computes them, for the compiler to check.",
                 *[f" * {line}" for line in GENERATED.splitlines()], " */",
                 *[f'#include "{header}"' for header in self.spec.entry], "#include <stddef.h>", "",
                 "#ifdef __cplusplus", "#define ABI_PIN(condition, name) static_assert(condition, name)",
                 "#define ABI_ALIGNOF(T) alignof(T)", "#else",
                 "#define ABI_PIN(condition, name) _Static_assert(condition, name)",
                 "#define ABI_ALIGNOF(T) _Alignof(T)", "#endif", "",
                 'ABI_PIN(sizeof(void *) == 8, "the pins below are for LP64");']
        for struct in self.api.structs:
            name = display(struct.c_name)
            spelled = struct.spelling
            lines.append(f'ABI_PIN(sizeof({spelled}) == {struct.size} && ABI_ALIGNOF({spelled}) == {struct.align}, '
                         f'"{name}");')
            for designator, member in leaf_fields(self.api, struct):
                lines.append(f"ABI_PIN(offsetof({spelled}, {designator}) == {member.offset} && "
                             f'sizeof((({spelled} *)0)->{designator}) == {member.size}, "{name}.{designator}");')
        for constant in self.api.constants:
            lines.append(f'ABI_PIN({constant.name} == {c_literal(constant)}, "{constant.name}");')
        lines += ["", "int main(void) {", "    return 0;", "}"]
        return "\n".join(lines) + "\n"


RUST_HARNESS = r'''/// The size of the field `field` selects, without reading it.
const fn field_size<T, F>(_field: fn(&T) -> &F) -> usize {
    size_of::<F>()
}

/// Each struct's size and alignment and each field's offset and size, keyed as the probe prints them. The
/// values are constants, so the test holds one table instead of code per field.
macro_rules! layouts {
    ($($c:literal => $rust:ty { $($field:literal: $($member:ident).+,)* })*) => {&[$(
        (concat!("S ", $c, " size"), size_of::<$rust>()),
        (concat!("S ", $c, " align"), align_of::<$rust>()),
        $(
            (concat!("F ", $c, " ", $field, " offset"), offset_of!($rust, $($member).+)),
            (concat!("F ", $c, " ", $field, " size"), field_size(|value: &$rust| &value.$($member).+)),
        )*
    )*]};
}

/// Each constant, keyed as the probe prints it; its decimal text is compared with the text C prints for its own
/// value.
macro_rules! constants {
    ($($c:literal => $value:expr,)*) => {&[$((concat!("C ", $c), &$value),)*]};
}

fn compiler(name: &str) -> String {
    let variable = if name == "cc" { "CC" } else { "CXX" };
    std::env::var(variable).unwrap_or_else(|_| name.to_owned())
}

fn include_arguments(crate_root: &Path, scratch: &Path) -> Vec<String> {
    let mut arguments = Vec::new();
    let overridden = INCLUDE_OVERRIDE.and_then(std::env::var_os);
    for (position, directory) in INCLUDES.iter().enumerate() {
        let directory = match (&overridden, position) {
            (Some(directory), 0) => PathBuf::from(directory),
            _ => crate_root.join(directory),
        };
        arguments.push(format!("-I{}", directory.display()));
    }
    if let Some(handle_types) = CUDA_HANDLE_TYPES {
        let cuda = std::env::var_os("CUGEO_GEOMETRY_CUDA_TEST_CUDA_INCLUDE")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/usr/local/cuda/include"));
        let cuda = if cuda.join("cuda.h").is_file() {
            cuda
        } else {
            std::fs::write(scratch.join("cuda.h"), handle_types).unwrap();
            scratch.to_path_buf()
        };
        arguments.push(format!("-isystem{}", cuda.display()));
    }
    arguments
}

fn compile(name: &str, flags: &[&str], arguments: &[String], source: &Path, output: &[&str]) {
    let compiler = compiler(name);
    let result = Command::new(&compiler)
        .args(flags)
        .args(["-Wall", "-Wextra", "-Werror"])
        .args(arguments)
        .arg(source)
        .args(output)
        .output()
        .unwrap_or_else(|error| panic!("{compiler}: {error}"));
    assert!(
        result.status.success(),
        "{compiler} {flags:?} {}:\n{}",
        source.display(),
        String::from_utf8_lossy(&result.stderr)
    );
}

fn c_layout(binary: &Path) -> BTreeMap<String, String> {
    let output = Command::new(binary).output().unwrap();
    assert!(output.status.success(), "{}: {}", binary.display(), output.status);
    let mut table = BTreeMap::new();
    for line in String::from_utf8(output.stdout).unwrap().lines() {
        match line.split_whitespace().collect::<Vec<_>>().as_slice() {
            ["S", name, size, align] => {
                table.insert(format!("S {name} size"), size.to_string());
                table.insert(format!("S {name} align"), align.to_string());
            }
            ["F", name, field, offset, size] => {
                table.insert(format!("F {name} {field} offset"), offset.to_string());
                table.insert(format!("F {name} {field} size"), size.to_string());
            }
            ["C", name, value] => {
                table.insert(format!("C {name}"), value.to_string());
            }
            _ => panic!("unexpected probe line: {line}"),
        }
    }
    table
}

fn differences(c: &BTreeMap<String, String>, rust: &BTreeMap<String, String>) -> Vec<String> {
    let mut found = Vec::new();
    for (key, value) in c {
        match rust.get(key) {
            Some(mirrored) if mirrored == value => {}
            Some(mirrored) => found.push(format!("{key}: C {value}, Rust {mirrored}")),
            None => found.push(format!("{key}: C {value}, no Rust item")),
        }
    }
    for key in rust.keys().filter(|key| !c.contains_key(*key)) {
        found.push(format!("{key}: Rust only"));
    }
    found
}

#[test]
fn c_and_cpp_layouts_match_every_rust_field() {
    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch = std::env::temp_dir().join(format!("abi-layout-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let arguments = include_arguments(crate_root, &scratch);
    let rust = rust_layout();
    for (position, (name, flags)) in VARIANTS.iter().enumerate() {
        let binary = scratch.join(format!("probe-{position}"));
        let output = ["-o", binary.to_str().unwrap()];
        compile(name, flags, &arguments, &crate_root.join(PROBE), &output);
        let c = c_layout(&binary);
        assert!(c.len() > 2, "{name} {flags:?}: the probe printed no layout");
        let found = differences(&c, &rust);
        assert!(found.is_empty(), "{name} {flags:?}:\n{}", found.join("\n"));
    }
    if let Some(pins) = PINS {
        let c11 = ["-std=c11", "-pedantic-errors", "-fsyntax-only"];
        let cxx17 = ["-x", "c++", "-std=c++17", "-pedantic-errors", "-fsyntax-only"];
        for (name, flags) in [("cc", &c11[..]), ("c++", &cxx17[..])] {
            compile(name, flags, &arguments, &crate_root.join(pins), &[]);
        }
    }
    std::fs::remove_dir_all(scratch).unwrap();
}'''
