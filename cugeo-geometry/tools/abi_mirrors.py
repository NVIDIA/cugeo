#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generator: the Rust mirrors, layout probes and layout pins of cuGeo's public C headers, and the
renderings of the status-class tables, written into a build directory when a build needs them.

    uv run --no-project python tools/abi_mirrors.py OUT_DIR [NAME ...] [--depfile FILE] [--root DIR]

Nothing it writes is checked in: the cargo build scripts of cugeo-geometry-cuda's Rust binding,
cugeo-geometry-execution, cugeo-geometry-execution-c and cugeo-geometry-sql (through `tools/abi_build.rs`) and the CMake
projects of cugeo-geometry-cudf and cudf-interop run it into their build directories, so the build is the
mirror check. It writes each named output (every output when none is named) as `OUT_DIR/NAME`,
rewriting only a file whose bytes differ, so an unchanged output keeps its timestamp. Every output
but `status_classes.json` starts with the two SPDX header lines. `--depfile`
writes a Make depfile whose target is the first output written and whose prerequisites are every
input: each file and directory under the header include directories, the status-class tables, the
Rust enumerations they are validated against, the contract digest helper and this generator's own
modules. `status_tables()` returns the JSON rendering parsed, for tools and tests that read the tables.

The headers are the authority. libclang (the library the SQL parser's bindgen step already requires)
parses each header set below; the parse decides every struct, field, type, layout and constant, so no
second C parser exists. From that one parse the generator renders, for each set:

- cugeo-geometry-cuda (`cugeo/geometry/cuda/api.h`, `cugeo/geometry/cuda/cuda_interop.h`): `cugeo_geometry_cuda_raw.rs` (every struct,
  constant and the entry-point signatures the binding loads; the binding's `raw` module) and the layout
  test `cugeo_geometry_cuda_layout.rs` (the binding's `tests/layout.rs`) with its probe `cugeo_geometry_cuda_layout_probe.c`;
- cugeo-geometry-cudf (`cugeo/geometry/cudf/api.h`): `cugeo_geometry_cudf_api.rs` (every struct, constant, opaque handle, callback
  type and the status table; cugeo-geometry-execution's `data::c_abi::api`), the layout test module
  `cugeo_geometry_cudf_layout.rs` (cugeo-geometry-execution's `tests/c_abi/data_c_abi/layout.rs`) with its probe
  `cugeo_geometry_cudf_layout_probe.c`, and the LP64 pins `cugeo_geometry_cudf_layout_pins.c`, which cugeo-geometry-cudf's descriptor
  tests also compile;
- fragment (`cugeo/geometry/fragment.h`, `cugeo/geometry/function.h`), whose Rust structs in
  `crates/execution-c/src` are the source and the header is written to match them: the layout
  test `fragment_layout.rs` (cugeo-geometry-execution-c's `tests/layout.rs`) with its probe
  `fragment_layout_probe.c`, and the LP64 pins `fragment_layout_pins.c`.

The status-class tables (`tools/status_classes.py` renders them; its docstring names the tables and
the outputs) are validated against the status enumerators of the same parse, and rendered with the
mirrors: cudf-interop's `classify`, cugeo-geometry-cudf's status mappers, the Rust SQLSTATE, exhaustion and
refusal-class functions, and `status_classes.json`.

Each layout test compiles its probe with the C (and, where the set says, C++)
compiler, so the compiler's own layout of the header is the oracle: for every
public struct it compares size, alignment and every field's offset and size,
and every constant's value, with the Rust item. A pin file asserts the same
numbers, computed by libclang, with `_Static_assert`.

It exits 2, writing nothing, when a name is no output, when libclang or a header cannot be read,
and when the headers hold a construct the generator does not model exactly: a
declaration other than a typedef, struct, enum, function or macro; a variable;
a union; an anonymous struct or union member; a bitfield; an attribute on a
struct or field, or any layout that is not the `#[repr(C)]` layout of the
fields (alignment and packing); an attribute on a typedef; an enum-typed,
foreign aggregate or non-integer, non-binary64 scalar member or parameter
(`long double`, `__float128`, `_Float16`, `__int128`, complex, vector);
`volatile` or `_Atomic` anywhere in a declared type (a typedef, a field, a
parameter as written, its array-bracket qualifiers included, a function, a
variable, and every typedef those types name); a flexible array member; a variadic or unprototyped function; a
function type with a calling convention other than C's or with an attribute;
an entry point with an attribute other than visibility, `nonnull`,
`warn_unused_result` and `deprecated` (which leave the ABI alone), or without
default visibility and external linkage; an incomplete struct by value; a
non-integer object-like macro, or one whose type is wider than 64 bits, `char`
or `bool`; an enumeration or enumerator initializer wider than 64 bits; a
constant declared twice or outside its Rust type; an enumeration without a
carrier, or whose carrier is no typedef of a fixed-width integer, named by its
path and line; Rust names that collide; a fragment struct or constant without its
Rust item; a libclang that numbers a kind the parse reads otherwise
(`Clang.calibrate`). Nothing is skipped silently. A parameter of array or
function type is the pointer C adjusts it to; `const`, `restrict` and `static`
in its brackets leave the ABI alone and are dropped.

A macro's Rust constant has the C type of its expression: a fixed-width or
size typedef (`uint64_t`, `size_t`) by its name, otherwise the integer type it
denotes. C gives an enumerator `int`, so each enumeration names its type in the
header: its carrier is the typedef declared immediately before it in the same
header, which must name one of `int8_t` through `uint64_t`. An enumerator's
Rust type is its carrier's; its value is read in the enumeration's integer
type and must fit that type. That the fields and parameters holding an
enumeration use its carrier, and that the carrier is the narrowest of them, is
a header convention this tool does not verify: no declaration ties a field or
an `arguments` element to the enumeration it holds. Rust output holds items
only, so that a module can `include!` it, and is not formatted.

libclang is found through LIBCLANG_PATH (a file or directory, as for
bindgen), then `llvm-config --libdir`, then the newest `libclang*.so*` under
the usual library directories. BINDGEN_EXTRA_CLANG_ARGS is passed to the
parse, as bindgen does, for hosts whose libclang lacks its resource headers;
the gcc include directory is added when it is not given. `cuda.h` comes from
CUDA_HOME, CUDA_PATH or /usr/local/cuda; without it the parse declares the
two CUDA driver handle types the headers use, as `cuda.h` declares them, so a
host without the CUDA toolkit renders the same files.

This file is the command line and the driver. The generator's modules, each
with its contract in its docstring: `abi_model.py` (the parsed model and the
header sets), `abi_libclang.py` (the libclang binding and its calibration),
`abi_parser.py` (the header parse), `abi_checks.py` (the model checks and the
carrier typing of constants), `abi_rust.py` (the Rust mirrors), `abi_probes.py`
(the layout probes, layout tests and pins) and `abi_status.py` (the status
enumerations `status_classes.py` renders).

`CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST` and `CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST` are string metadata supplied by
`backends/cuda/cmake/ContractDigest.cmake`. Both the declaration parse
and macro evaluation use its temporary generated includes. These named metadata
exceptions leaves the refusal of other non-integer object-like macros intact.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from abi_libclang import Clang
from abi_model import Api, GenerationError, HeaderSet, SETS, CUGEO_GEOMETRY_CUDA, CUGEO_GEOMETRY_CUDF
from abi_parser import Parser
from abi_probes import ProbeRenderer
from abi_rust import RustRenderer
from abi_status import statuses
from project_root import ROOT
import status_classes

SUBPROCESS_TIMEOUT_SECONDS = 120

SPDX_HEADER = ("// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
               "// SPDX-License-Identifier: Apache-2.0\n\n")


def output_names(sets: tuple[HeaderSet, ...] = SETS) -> list[str]:
    """Every output the generator renders for `sets`, by its path in the output directory."""
    names = []
    for spec in sets:
        names += [spec.rust.path] if spec.rust is not None else []
        names += [spec.probe.source, spec.probe.test] + ([spec.pins] if spec.pins else [])
        names += [spec.enumerations] if spec.enumerations else []
    if CUGEO_GEOMETRY_CUDA in sets and CUGEO_GEOMETRY_CUDF in sets:
        names += list(status_classes.OUTPUTS)
    return names


def table_paths() -> list[str]:
    """The status-class tables, relative to the project root."""
    return list(status_classes.TABLES)


def header_dirs(sets: tuple[HeaderSet, ...] = SETS) -> list[str]:
    """Every include directory a header set parses, relative to the project root."""
    return sorted({directory for spec in sets for directory in spec.include_dirs + spec.probe.include_dirs})


def contract_inputs() -> list[str]:
    """The normative digest helper and its external header template, relative to the project."""
    return ["backends/cuda/cmake/ContractDigest.cmake",
            "backends/cuda/cmake/contract_digest.h.in"]


def inputs(root: Path) -> list[Path]:
    """Every file and directory whose change can change an output: the header include directories and
    everything under them, the tables, the Rust enumerations they are validated against, the contract
    digest helper and the generator's loaded modules."""
    found = []
    for directory in header_dirs():
        for parent, _, files in os.walk(root / directory):
            found += [Path(parent)] + [Path(parent) / name for name in files]
    found += [root / path for path in table_paths() + contract_inputs()]
    found += [root / path for path, _ in status_classes.ENUM_INPUTS]
    tools = Path(__file__).resolve().parent
    found += [Path(module.__file__).resolve() for module in list(sys.modules.values())
              if getattr(module, "__file__", None) and Path(module.__file__).resolve().parent == tools]
    return sorted(set(found))


@contextmanager
def contract_header(root: Path, backend: str = "cugeo-geometry-cuda"):
    """Stage the canonical generated include; refuse failed, malformed or missing helper output."""
    with tempfile.TemporaryDirectory(prefix="abi-contract-") as directory:
        include = Path(directory)
        sdk = backend == "cugeo-geometry-cuda"
        header = include / ("cugeo/geometry/cuda/contract_digest.h" if sdk else "cugeo/geometry/cudf/contract_digest.h")
        command = ["cmake", f"-DSOURCE_ROOT={root / 'backends' / ('cuda' if sdk else 'cudf')}", f"-DCONTRACT={backend}",
                   f"-DOUTPUT_HEADER={header}", "-P", str(root / contract_inputs()[0])]
        try:
            # CLICOLOR_FORCE (set by Jupyter kernels) makes CMake color message() output.
            environment = {key: value for key, value in os.environ.items() if key != "CLICOLOR_FORCE"}
            result = subprocess.run(command, capture_output=True, text=True, check=False, env=environment,
                                    timeout=SUBPROCESS_TIMEOUT_SECONDS)
        except OSError as error:
            raise GenerationError(f"contract digest helper cannot start: {error}") from error
        except subprocess.TimeoutExpired as error:
            raise GenerationError(f"contract digest helper timed out after {SUBPROCESS_TIMEOUT_SECONDS} s: "
                                  f"{subprocess.list2cmdline(command)}") from error
        match = re.fullmatch(r"CONTRACT_DIGEST=([0-9a-f]{64})\n", result.stderr)
        if result.returncode or result.stdout or not match or not header.is_file():
            raise GenerationError(f"contract digest helper failed or printed invalid output: "
                                  f"{result.returncode}: {result.stdout}{result.stderr}")
        yield include, match.group(1)


def outputs(root: Path, clang: Clang, sets: tuple[HeaderSet, ...] = SETS) -> dict[str, str]:
    """Every output for `sets`, by its name."""
    rendered: dict[str, str] = {}
    apis: dict[str, Api] = {}
    with contract_header(root) as (include, digest), contract_header(root, "cugeo-geometry-cudf") as (cudf_include, cudf_digest):
        for spec in sets:
            api = apis[spec.name] = Parser(clang, root, spec, (include, cudf_include)).parse()
            if spec.rust is not None:
                rendered[spec.rust.path] = RustRenderer(spec, api, digest if spec == CUGEO_GEOMETRY_CUDA else cudf_digest if spec == CUGEO_GEOMETRY_CUDF else None).render()
            probe = ProbeRenderer(spec, api)
            rendered[spec.probe.source] = probe.c_probe()
            rendered[spec.probe.test] = probe.rust_test()
            if spec.pins:
                rendered[spec.pins] = probe.pins()
            if spec.enumerations:
                rendered[spec.enumerations] = probe.enumerations()
    if CUGEO_GEOMETRY_CUDA in sets and CUGEO_GEOMETRY_CUDF in sets:
        rendered.update(status_classes.render(root, statuses(apis[CUGEO_GEOMETRY_CUDA.name], "CUGEO_GEOMETRY_CUDA_SUCCESS"),
                                              statuses(apis[CUGEO_GEOMETRY_CUDF.name], "CUGEO_GEOMETRY_CUDF_SUCCESS"), GenerationError))
    assert sorted(rendered) == sorted(output_names(sets)), "rendered outputs differ from output_names()"
    return {name: text if name.endswith(".json") else SPDX_HEADER + text for name, text in rendered.items()}


def status_tables(root: Path = ROOT) -> dict:
    """The status-class tables with the status values, as `status_classes.json` renders them."""
    rendered = outputs(root, Clang(), (CUGEO_GEOMETRY_CUDA, CUGEO_GEOMETRY_CUDF))
    return json.loads(rendered[status_classes.JSON_COPY])


def depfile(target: Path, prerequisites: list[Path]) -> str:
    def escaped(path: Path) -> str:
        return str(path).replace("\\", "\\\\").replace(" ", "\\ ").replace("#", "\\#").replace("$", "$$")
    return "".join([f"{escaped(target)}:"] + [f" \\\n  {escaped(path)}" for path in prerequisites]) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out_dir", type=Path, help="the directory the outputs are written under")
    parser.add_argument("names", nargs="*", help="the outputs to write (default: every output)")
    parser.add_argument("--depfile", type=Path, help="write a Make depfile of the inputs here")
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="project root (default: the project this tool belongs to)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    unknown = sorted(set(args.names) - set(output_names()))
    if unknown:
        print(f"abi_mirrors: no such output: {', '.join(unknown)}; the outputs are {', '.join(output_names())}",
              file=sys.stderr)
        return 2
    try:
        rendered = outputs(root, Clang())
    except GenerationError as error:
        print(f"abi_mirrors: {error}", file=sys.stderr)
        return 2
    names = args.names or list(rendered)
    for name in names:
        target = args.out_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.read_text(encoding="utf-8") != rendered[name]:
            target.write_text(rendered[name], encoding="utf-8")
    if args.depfile:
        args.depfile.parent.mkdir(parents=True, exist_ok=True)
        args.depfile.write_text(depfile((args.out_dir / names[0]).resolve(), inputs(root)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
