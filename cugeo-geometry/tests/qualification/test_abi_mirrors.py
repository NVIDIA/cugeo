# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/abi_mirrors.py: the mirrors, probes, pins and status-class renderings the build writes
follow the headers and tables, and the depfile names every input the build must watch.

The failing cases edit a header or the environment in a copy of the header directories and tables, never
the checkout. Every construct the generator does not model exactly is a
negative control that must exit 2 with its refusal. The ABI mirror cases require libclang:
without it the tool exits 2 and those tests fail rather than skip. ContractDigestTests checks the
header digest against an independent Python/hashlib model and needs only CMake.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import abi_libclang  # noqa: E402
import abi_mirrors  # noqa: E402

CUDF_HEADER = "backends/cudf/include/cugeo/geometry/cudf/api.h"
CUDA_HEADER = "backends/cuda/include/cugeo/geometry/cuda/api.h"
FRAGMENT_HEADER = "crates/execution-c/include/cugeo/geometry/fragment.h"
CUDF_MIRROR = "cugeo_geometry_cudf_api.rs"
CUDA_MIRROR = "cugeo_geometry_cuda_raw.rs"
ARROW_HEADER = "backends/cuda/include/cugeo/geometry/cuda/arrow_c_device.h"
WKB_HEADER = "backends/cuda/include/cugeo/geometry/cuda/cuda_interop/wkb.h"
COMMON_HEADER = "backends/cuda/include/cugeo/geometry/cuda/cuda_interop/common.h"
CUDF_CONTEXT = "typedef struct cugeo_geometry_cudf_context cugeo_geometry_cudf_context;"
IDENTITY_END = "} cugeo_geometry_cuda_geometry_identity;"
AVAILABLE_FN = "typedef uint64_t (*cugeo_geometry_cuda_device_allocator_available_fn)(void *user_data);"
CONTEXT_RELEASE = "CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_context_release(cugeo_geometry_cuda_context*);"
IDENTITY_START = "typedef struct {\n    uint64_t hi, lo, assurance_hi, assurance_lo;"


def identity_with(*members: str) -> str:
    """`cugeo_geometry_cuda_geometry_identity` with `members` appended."""
    return "".join(f"    {member}\n" for member in members) + IDENTITY_END


# (case, header, old text, new text, a fragment of the refusal): each edit must make the tool exit 2.
REFUSED_HEADERS = (
    ("a header that does not compile", CUDF_HEADER, CUDF_CONTEXT, CUDF_CONTEXT + "\n#error broken header",
     "header parse failed"),
    ("a top-level static assertion", CUDF_HEADER, CUDF_CONTEXT, CUDF_CONTEXT + '\n_Static_assert(1, "added");',
     "cursor kind 602 is not mirrored"),
    ("a bitfield", CUDA_HEADER, "    int32_t srid;", "    int32_t srid : 16;",
     "srid: bitfields are not mirrored"),
    ("an anonymous union in padding", ARROW_HEADER, "    ArrowDeviceType device_type;\n",
     "    ArrowDeviceType device_type;\n    union { uint32_t added_int; float added_float; };\n",
     "struct ArrowDeviceArray: anonymous struct and union members are not mirrored"),
    ("an anonymous struct member", CUDA_HEADER, IDENTITY_END, identity_with("struct { uint32_t added; };"),
     "cugeo_geometry_cuda_geometry_identity: anonymous struct and union members are not mirrored"),
    ("a named union member", CUDA_HEADER, IDENTITY_END, identity_with("union { uint32_t u; float f; } added;"),
     "cugeo_geometry_cuda_geometry_identity.added: unions and foreign aggregates are not mirrored"),
    ("a foreign struct member", CUDA_HEADER, IDENTITY_END,
     IDENTITY_END + "\n#include <time.h>\ntypedef struct { struct tm added; } cugeo_geometry_cuda_added_desc;",
     "cugeo_geometry_cuda_added_desc.added: unions and foreign aggregates are not mirrored"),
    ("an aligned member", CUDA_HEADER, "    int32_t srid;",
     "    int32_t srid __attribute__((aligned(16)));",
     "cugeo_geometry_cuda_geometry_identity.srid: cursor kind 441 (an attribute"),
    ("an _Alignas member", CUDA_HEADER, "    int32_t srid;", "    _Alignas(16) int32_t srid;",
     "cugeo_geometry_cuda_geometry_identity.srid: cursor kind 441 (an attribute"),
    ("a packed struct", CUDA_HEADER, IDENTITY_START, IDENTITY_START.replace("struct", "struct __attribute__((packed))"),
     "cugeo_geometry_cuda_geometry_identity: cursor kind 408 in a struct is not mirrored"),
    ("a struct under #pragma pack", CUDA_HEADER, IDENTITY_START, "#pragma pack(push, 4)\n" + IDENTITY_START,
     "cugeo_geometry_cuda_geometry_identity: the C layout is not the repr(C) layout"),
    ("an enum declared in a struct", CUDA_HEADER, IDENTITY_END,
     identity_with("enum cugeo_geometry_cuda_added_kind { CUGEO_GEOMETRY_CUDA_ADDED_KIND_A = 1 } added;"),
     "cugeo_geometry_cuda_geometry_identity: cursor kind 5 in a struct is not mirrored"),
    ("an enum-typed member", CUDA_HEADER, IDENTITY_END,
     IDENTITY_END + "\ntypedef uint32_t cugeo_geometry_cuda_added_word;\nenum cugeo_geometry_cuda_added_kind { CUGEO_GEOMETRY_CUDA_ADDED_KIND_A = 1 };\n"
     "typedef struct { enum cugeo_geometry_cuda_added_kind added; } cugeo_geometry_cuda_added_desc;",
     "type enum cugeo_geometry_cuda_added_kind is not mirrored"),
    ("an unprototyped function pointer member", CUDA_HEADER, IDENTITY_END, identity_with("void (*added)();"),
     "function pointers need a prototype"),
    ("a variadic callback", CUDF_HEADER, CUDF_CONTEXT, CUDF_CONTEXT + "\ntypedef void (*cugeo_geometry_cudf_added_fn)(const char *, ...);",
     "variadic functions are not mirrored"),
    ("a pointer to a foreign complete struct", CUDF_HEADER, CUDF_CONTEXT,
     "#include <time.h>\n" + CUDF_CONTEXT + "\ntypedef void (*cugeo_geometry_cudf_added_fn)(const struct tm *);",
     "struct tm: a complete struct outside the header set is not mirrored"),
    ("an incomplete struct by value", CUDF_HEADER, CUDF_CONTEXT,
     CUDF_CONTEXT + "\nstruct cugeo_geometry_cudf_added;\ntypedef void (*cugeo_geometry_cudf_added_fn)(struct cugeo_geometry_cudf_added);",
     "struct cugeo_geometry_cudf_added is incomplete and passed by value"),
    ("a union", CUDF_HEADER, CUDF_CONTEXT, CUDF_CONTEXT + "\nunion cugeo_geometry_cudf_added { uint32_t u; float f; };",
     "union cugeo_geometry_cudf_added: unions are not mirrored"),
    ("a typedef of an untagged union", CUDF_HEADER, CUDF_CONTEXT,
     CUDF_CONTEXT + "\ntypedef union { uint32_t u; float f; } cugeo_geometry_cudf_word;", "union cugeo_geometry_cudf_word: unions are not mirrored"),
    ("a variable", CUDF_HEADER, CUDF_CONTEXT, CUDF_CONTEXT + "\nextern int cugeo_geometry_cudf_added_global;",
     "cugeo_geometry_cudf_added_global: variables are not mirrored"),
    ("a string macro", CUDA_HEADER, "#include <stdint.h>",
     '#include <stdint.h>\n#define CUGEO_GEOMETRY_CUDA_ADDED_NAME "added"', "macro CUGEO_GEOMETRY_CUDA_ADDED_NAME is not an integer"),
    ("a macro defined twice", COMMON_HEADER, "#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_COMMON_H\n",
     "#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_COMMON_H\n#define CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT 2u\n",
     "constants declared twice: ['CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT']"),
    ("a macro named as an enumerator", WKB_HEADER, "    CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN = 3,",
     "    CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN = 3,\n#define CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL 0", "constants declared twice"),
    ("a constant outside its Rust type", WKB_HEADER, "    CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN = 3,",
     "    CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN = 300,", "CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN = 300 does not fit u8"),
    ("a missing mirrored function", CUDA_HEADER, "CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_context_release(cugeo_geometry_cuda_context*);\n", "",
     "functions not declared: ['cugeo_geometry_cuda_context_release']"),
    ("an unprototyped function", CUDA_HEADER, "CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_context_release(cugeo_geometry_cuda_context*);",
     "CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_context_release();", "cugeo_geometry_cuda_context_release: a function declaration needs a prototype"),
    ("an alias over different signatures", CUDA_HEADER, "CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_geometry_release(cugeo_geometry_cuda_geometry*);",
     "CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_geometry_release(cugeo_geometry_cuda_geometry*, int32_t);", "Release: cugeo_geometry_cuda_context_release"),
    ("a struct named as a function alias", CUDA_HEADER, IDENTITY_END,
     IDENTITY_END + "\ntypedef struct { int32_t added; } cugeo_geometry_cuda_release;", "Rust names collide: ['Release']"),
    ("two structs of one Rust name that differ", CUDA_HEADER, IDENTITY_END,
     IDENTITY_END + "\ntypedef struct { int32_t added; } cugeo_geometry_cuda_geometry_identity_t;",
     "cugeo_geometry_cuda_geometry_identity_t and cugeo_geometry_cuda_geometry_identity share GeometryIdentity but differ"),
    ("anonymous structs of one Rust name that differ", CUDA_HEADER,
     "edge_skips;\n    struct { cugeo_geometry_cuda_point_region_branch branch; cugeo_geometry_cuda_point_region_fallback fallback_reason; } "
     "point_region_path;",
     "edge_skips;\n    struct { uint32_t branch, fallback_reason, added; } point_region_path;",
     "share PointRegionPath but differ"),
    ("an ms_abi callback", CUDA_HEADER, AVAILABLE_FN, AVAILABLE_FN.replace("(*", "(__attribute__((ms_abi)) *"),
     "calling convention"),
    ("an ms_abi entry point", CUDA_HEADER, CONTEXT_RELEASE, "__attribute__((ms_abi)) " + CONTEXT_RELEASE,
     "calling convention"),
    ("an ms_abi function pointer member", CUDA_HEADER, IDENTITY_END,
     identity_with("void (__attribute__((ms_abi)) *added)(void);"), "calling convention"),
    ("an unprototyped function parameter", CUDF_HEADER, CUDF_CONTEXT, CUDF_CONTEXT + "\ntypedef void (*cugeo_geometry_cudf_added_fn)(int g());",
     "function pointers need a prototype"),
    ("a noreturn callback", CUDF_HEADER, CUDF_CONTEXT,
     CUDF_CONTEXT + "\ntypedef void (*cugeo_geometry_cudf_added_fn)(void) __attribute__((noreturn));",
     "attributes of a function type are not mirrored"),
    ("a noreturn entry point", CUDA_HEADER, CONTEXT_RELEASE, "_Noreturn " + CONTEXT_RELEASE,
     "cugeo_geometry_cuda_context_release: attributes ['_Noreturn'] on an entry point are not mirrored"),
    ("a weak entry point", CUDA_HEADER, CONTEXT_RELEASE, CONTEXT_RELEASE.replace(");", ") __attribute__((weak));"),
     "cugeo_geometry_cuda_context_release: attributes ['weak'] on an entry point"),
    ("an entry point with an assembler name", CUDA_HEADER, CONTEXT_RELEASE,
     CONTEXT_RELEASE.replace(");", ") __asm__(\"cugeo_geometry_cuda_other_release\");"),
     "cugeo_geometry_cuda_context_release: attributes ['cursor kind 407'] on an entry point"),
    ("an aliased entry point", CUDA_HEADER, CONTEXT_RELEASE,
     CONTEXT_RELEASE.replace(");", ") __attribute__((alias(\"cugeo_geometry_cuda_other_release\")));"),
     "cugeo_geometry_cuda_context_release: attributes ['alias'] on an entry point"),
    ("a cold entry point", CUDA_HEADER, CONTEXT_RELEASE, CONTEXT_RELEASE.replace(");", ") __attribute__((cold));"),
     "cugeo_geometry_cuda_context_release: attributes ['cold'] on an entry point"),
    ("an unavailable entry point", CUDA_HEADER, CONTEXT_RELEASE,
     CONTEXT_RELEASE.replace(");", ") __attribute__((unavailable));"),
     "cugeo_geometry_cuda_context_release: attributes ['unavailable'] on an entry point"),
    ("an allowed attribute beside a refused one", CUDA_HEADER, CONTEXT_RELEASE,
     CONTEXT_RELEASE.replace(");", ") __attribute__((nonnull, weak));"),
     "cugeo_geometry_cuda_context_release: attributes ['weak'] on an entry point"),
    ("a hidden entry point", CUDA_HEADER, CONTEXT_RELEASE,
     CONTEXT_RELEASE.replace("CUGEO_GEOMETRY_CUDA_API", '__attribute__((visibility("hidden")))'),
     "cugeo_geometry_cuda_context_release: an entry point without default visibility"),
    ("a static entry point", CUDA_HEADER, CONTEXT_RELEASE,
     "static inline void cugeo_geometry_cuda_context_release(cugeo_geometry_cuda_context *context) { (void)context; }",
     "cugeo_geometry_cuda_context_release: an entry point without external linkage"),
    ("an aligned typedef", CUDF_HEADER, CUDF_CONTEXT,
     CUDF_CONTEXT + "\ntypedef uint64_t cugeo_geometry_cudf_added_word __attribute__((aligned(4)));",
     "cugeo_geometry_cudf_added_word: attribute cursor kinds"),
    ("a 128-bit macro", CUDA_HEADER, "#include <stdint.h>",
     "#include <stdint.h>\n#define CUGEO_GEOMETRY_CUDA_ADDED_WIDE (((__uint128_t)1 << 64) + 5)",
     "macro CUGEO_GEOMETRY_CUDA_ADDED_WIDE has a 16-byte type"),
    ("a 128-bit enumerator", WKB_HEADER, "    CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN = 3,",
     "    CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN = 3,\n    CUGEO_GEOMETRY_CUDA_WKB_ROW_ADDED_WIDE = (((__uint128_t)1 << 64) + 5),",
     "CUGEO_GEOMETRY_CUDA_WKB_ROW_ADDED_WIDE: an initializer wider than 64 bits"),
    ("a 128-bit enumeration", CUDA_HEADER, IDENTITY_END,
     IDENTITY_END + "\nenum cugeo_geometry_cuda_added_wide : __uint128_t { CUGEO_GEOMETRY_CUDA_ADDED_WIDE_A = 1 };",
     "enum cugeo_geometry_cuda_added_wide: enumerators wider than 64 bits are not mirrored"),
    ("a char macro", CUDA_HEADER, "#include <stdint.h>",
     "#include <stdint.h>\n#define CUGEO_GEOMETRY_CUDA_ADDED_CHAR ((char)1)",
     "macro CUGEO_GEOMETRY_CUDA_ADDED_CHAR: a constant of type char is not mirrored"),
    ("a bool macro", CUDA_HEADER, "#include <stdint.h>",
     "#include <stdint.h>\n#define CUGEO_GEOMETRY_CUDA_ADDED_FLAG ((_Bool)1)",
     "macro CUGEO_GEOMETRY_CUDA_ADDED_FLAG: a constant of type _Bool is not mirrored"),
    ("a floating macro", CUDA_HEADER, "#include <stdint.h>",
     "#include <stdint.h>\n#define CUGEO_GEOMETRY_CUDA_ADDED_HALF 0.5", "macro CUGEO_GEOMETRY_CUDA_ADDED_HALF is not an integer"),
    ("a 128-bit member", CUDA_HEADER, IDENTITY_END, identity_with("__int128 added;"), "type __int128 is not mirrored"),
    ("a long double member", CUDA_HEADER, IDENTITY_END, identity_with("long double added;"),
     "type long double is not mirrored"),
    # libclang parses for the host's target; on aarch64 it rejects __float128 before the generator sees it.
    ("a _Float128 parameter", CUDF_HEADER, CUDF_CONTEXT, CUDF_CONTEXT + "\ntypedef void (*cugeo_geometry_cudf_added_fn)(__float128);",
     "type __float128 is not mirrored" if platform.machine() == "x86_64" else
     "error: __float128 is not supported on this target"),
    ("a _Float16 member", CUDA_HEADER, IDENTITY_END, identity_with("_Float16 added;"), "type _Float16 is not mirrored"),
    ("a complex member", CUDA_HEADER, IDENTITY_END, identity_with("_Complex double added;"),
     "type _Complex double is not mirrored"),
    ("a vector member", CUDA_HEADER, IDENTITY_END, identity_with("int added __attribute__((vector_size(16)));"),
     "(__vector_size__(4 * sizeof(int)))) int is not mirrored"),
    ("an atomic member", CUDA_HEADER, IDENTITY_END, identity_with("_Atomic(uint64_t) added;"),
     "cugeo_geometry_cuda_geometry_identity.added: type _Atomic(uint64_t): _Atomic is not mirrored"),
    ("a volatile member", CUDA_HEADER, IDENTITY_END, identity_with("volatile uint32_t added;"),
     "type volatile uint32_t: volatile is not mirrored"),
    ("a member of a volatile typedef", CUDA_HEADER, IDENTITY_START,
     "typedef volatile uint32_t cugeo_geometry_cuda_added_word;\n" + IDENTITY_START.replace("uint64_t hi,", "cugeo_geometry_cuda_added_word added;\n"
                                                                                "    uint64_t hi,"),
     "cugeo_geometry_cuda_added_word: type volatile uint32_t: volatile is not mirrored"),
    ("a volatile array member", CUDA_HEADER, IDENTITY_END, identity_with("volatile uint8_t added[4];"),
     "type volatile uint8_t[4]: volatile is not mirrored"),
    ("a pointer-to-volatile member", CUDA_HEADER, IDENTITY_END, identity_with("volatile uint8_t *added;"),
     "cugeo_geometry_cuda_geometry_identity.added: type volatile uint8_t *: volatile is not mirrored"),
    ("a volatile anonymous struct member", CUDA_HEADER, IDENTITY_END,
     identity_with("volatile struct { uint32_t inner; } added;"), "volatile is not mirrored"),
    ("a callback taking a pointer to volatile", CUDF_HEADER, CUDF_CONTEXT,
     CUDF_CONTEXT + "\ntypedef void (*cugeo_geometry_cudf_added_fn)(volatile int *);",
     "cugeo_geometry_cudf_added_fn: type void (*)(volatile int *): volatile is not mirrored"),
    ("a volatile callback pointer typedef", CUDF_HEADER, CUDF_CONTEXT, CUDF_CONTEXT + "\ntypedef void (*volatile cugeo_geometry_cudf_added_fn)(void);",
     "cugeo_geometry_cudf_added_fn: type void (*volatile)(void): volatile is not mirrored"),
    ("an unused volatile integer typedef", CUDF_HEADER, CUDF_CONTEXT, CUDF_CONTEXT + "\ntypedef volatile uint32_t cugeo_geometry_cudf_added_word;",
     "cugeo_geometry_cudf_added_word: type volatile uint32_t: volatile is not mirrored"),
    ("an unused volatile opaque typedef", CUDF_HEADER, CUDF_CONTEXT,
     CUDF_CONTEXT + "\nstruct cugeo_geometry_cudf_added;\ntypedef volatile struct cugeo_geometry_cudf_added cugeo_geometry_cudf_added_handle;",
     "cugeo_geometry_cudf_added_handle: type volatile struct cugeo_geometry_cudf_added: volatile is not mirrored"),
    ("an unused atomic typedef", CUDF_HEADER, CUDF_CONTEXT, CUDF_CONTEXT + "\ntypedef _Atomic(uint32_t) cugeo_geometry_cudf_added_word;",
     "cugeo_geometry_cudf_added_word: type _Atomic(uint32_t): _Atomic is not mirrored"),
    ("a callback parameter with a volatile bracket", CUDF_HEADER, CUDF_CONTEXT,
     CUDF_CONTEXT + "\ntypedef void (*cugeo_geometry_cudf_added_fn)(int values[volatile 4]);",
     "cugeo_geometry_cudf_added_fn: type void (*)(int *volatile): volatile is not mirrored"),
    ("an entry-point parameter with a volatile bracket", CUDA_HEADER, CONTEXT_RELEASE,
     "CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_context_release(cugeo_geometry_cuda_context *contexts[volatile 1]);",
     "cugeo_geometry_cuda_context_release: type void (cugeo_geometry_cuda_context **volatile): volatile is not mirrored"),
    ("an entry-point parameter with an atomic bracket", CUDA_HEADER, CONTEXT_RELEASE,
     "CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_context_release(cugeo_geometry_cuda_context *contexts[_Atomic 1]);",
     "cugeo_geometry_cuda_context_release.contexts: _Atomic in a parameter declaration is not mirrored"),
    ("a volatile entry-point parameter", CUDA_HEADER, CONTEXT_RELEASE,
     "CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_context_release(cugeo_geometry_cuda_context *volatile context);",
     "cugeo_geometry_cuda_context_release: type void (cugeo_geometry_cuda_context *volatile): volatile is not mirrored"),
    ("an atomic callback parameter", CUDF_HEADER, CUDF_CONTEXT, CUDF_CONTEXT + "\ntypedef void (*cugeo_geometry_cudf_added_fn)(_Atomic int);",
     "cugeo_geometry_cudf_added_fn: type void (*)(_Atomic(int)): _Atomic is not mirrored"),
    ("a volatile parameter of a function pointer member", CUDA_HEADER, IDENTITY_END,
     identity_with("void (*added)(volatile int);"),
     "cugeo_geometry_cuda_geometry_identity.added: type void (*)(volatile int): volatile is not mirrored"),
    ("an unmirrored function with a volatile parameter", CUDF_HEADER, CUDF_CONTEXT,
     CUDF_CONTEXT + "\nvoid cugeo_geometry_cudf_added_unmirrored(volatile int *);",
     "cugeo_geometry_cudf_added_unmirrored: type void (volatile int *): volatile is not mirrored"),
    ("a parameter of a volatile array typedef", CUDF_HEADER, CUDF_CONTEXT,
     CUDF_CONTEXT + "\ntypedef int cugeo_geometry_cudf_added_row[4];\ntypedef void (*cugeo_geometry_cudf_added_fn)(volatile cugeo_geometry_cudf_added_row);",
     "volatile is not mirrored"),
    ("a flexible array member", CUDA_HEADER, IDENTITY_END, identity_with("uint8_t added[];"),
     "type uint8_t[] is not mirrored"),
    ("a fragment struct without its Rust item", FRAGMENT_HEADER, "typedef struct { uint32_t input, channel; } "
     "CuGeoGeometryProjection;", "typedef struct { uint32_t input, channel; } CuGeoGeometryProjection;\n"
     "typedef struct { uint32_t added; } CuGeoGeometryAdded;",
     "map each struct to its Rust item: ['CuGeoGeometryAdded']"),
    ("a fragment constant without its Rust item", FRAGMENT_HEADER, "  CUGEO_GEOMETRY_FRAGMENT_LAYER_SELECT = 3\n",
     "  CUGEO_GEOMETRY_FRAGMENT_LAYER_SELECT = 3,\n  CUGEO_GEOMETRY_FRAGMENT_LAYER_EXTRA = 4\n",
     "map each constant to its Rust item, or name its prefix as encoded in Rust code: "
     "['CUGEO_GEOMETRY_FRAGMENT_LAYER_EXTRA']"),
    ("a fragment mapping the headers do not declare", FRAGMENT_HEADER,
     "  CUGEO_GEOMETRY_FRAGMENT_LAYER_BINDER = 2,\n  CUGEO_GEOMETRY_FRAGMENT_LAYER_SELECT = 3\n",
     "  CUGEO_GEOMETRY_FRAGMENT_LAYER_BINDER = 2\n",
     "mapped names the headers do not declare: ['CUGEO_GEOMETRY_FRAGMENT_LAYER_SELECT']"),
)


def run(*arguments: str) -> tuple[int, str]:
    """`abi_mirrors.main(arguments)`'s exit status and its stdout and stderr."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        status = abi_mirrors.main(list(arguments))
    return status, output.getvalue()


def loaded_libc() -> Path:
    """The C library this process maps: a loadable shared library without libclang's entry points."""
    for line in Path("/proc/self/maps").read_text(encoding="utf-8").splitlines():
        path = line.split()[-1]
        if re.search(r"/libc\.so(\.\d+)*$", path):
            return Path(path)
    raise AssertionError("no libc mapping in /proc/self/maps")


class ContractDigestTests(unittest.TestCase):
    """Merge-tier script inputs and digest bytes specified by ContractDigest.cmake."""

    def setUp(self) -> None:
        self.scratch = Path(tempfile.mkdtemp(prefix="contract-digest-"))
        self.addCleanup(shutil.rmtree, self.scratch)
        self.root = self.scratch / "sdk"
        self.headers = {"cugeo/geometry/cuda/api.h": b"#include <stdint.h>\n",
                        "cugeo/geometry/cuda/cuda_interop.h": b"/* umbrella */\n",
                        "cugeo/geometry/cuda/cuda_interop/z.h": b"typedef int z;\r\n",
                        "cugeo/geometry/cuda/cuda_interop/a.h": b"/* a; @text@ ${text} \\ */\n"}
        self.populate(self.root, self.headers)

    def populate(self, root: Path, headers: dict[str, bytes]) -> None:
        for name, content in headers.items():
            path = root / "include" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    def expected(self, headers: dict[str, bytes], domain: str = "cugeo_geometry_cuda") -> str:
        records = [f"{domain}/public-contract\n".encode("ascii"), f"file-count={len(headers)}\n".encode("ascii")]
        for name, content in sorted(headers.items()):
            path = name.encode("utf-8").hex()
            digest = hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()
            records.append(f"file={path}:{digest}\n".encode("ascii"))
        return hashlib.sha256(b"".join(records)).hexdigest()

    def invoke(self, root: Path | None = None, output: Path | str | None = None, contract: str = "cugeo-geometry-cuda") -> subprocess.CompletedProcess:
        command = ["cmake", f"-DSOURCE_ROOT={root or self.root}", f"-DCONTRACT={contract}"]
        if output is not None:
            command.append(f"-DOUTPUT_HEADER={output}")
        command += ["-P", str(ROOT / "backends/cuda/cmake/ContractDigest.cmake")]
        return subprocess.run(command, cwd=self.scratch, capture_output=True, text=True,
                              timeout=abi_mirrors.SUBPROCESS_TIMEOUT_SECONDS)

    def digest(self, root: Path | None = None, output: Path | None = None) -> str:
        result = self.invoke(root, output)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout, "")
        match = re.fullmatch(r"CONTRACT_DIGEST=([0-9a-f]{64})\n", result.stderr)
        self.assertIsNotNone(match, result.stderr)
        return match.group(1)

    def test_script_matches_independent_framing_and_header(self) -> None:
        output = self.scratch / "generated/cugeo_geometry_cuda/contract_digest.h"
        expected = self.expected(self.headers)
        self.assertEqual(self.digest(output=output), expected)
        self.assertEqual(output.read_text(encoding="utf-8"),
                         "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
                         "// SPDX-License-Identifier: Apache-2.0\n\n"
                         "#ifndef CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST_H\n"
                         "#define CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST_H\n"
                         f'#define CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST "{expected}"\n#endif\n')
        output.write_text("unrelated generated bytes\n", encoding="utf-8")
        self.assertEqual(self.digest(), expected)

    def test_missing_nested_output_parent_preserves_protocol(self) -> None:
        output = self.scratch / "missing/nested/generated/cugeo_geometry_cuda/contract_digest.h"
        self.assertFalse(output.parent.exists())
        expected = self.expected(self.headers)
        self.assertEqual(self.digest(output=output), expected)
        self.assertIn(f'#define CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST "{expected}"', output.read_text())

    def test_missing_output_parents_in_source_or_alias_are_not_created(self) -> None:
        source = self.root / "include/cugeo/geometry/cuda"
        alias = self.scratch / "input-alias"
        alias.symlink_to(source)
        for parent in (source, alias):
            with self.subTest(parent=parent):
                missing = parent / "missing/nested"
                result = self.invoke(output=missing / "contract_digest.h")
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("CONTRACT_DIGEST=", result.stdout + result.stderr)
                self.assertFalse((parent / "missing").exists())

    def test_empty_output_and_file_as_parent_are_rejected(self) -> None:
        parent = self.scratch / "file"
        parent.write_bytes(b"retained bytes\n")
        for output in ("", parent / "nested/contract_digest.h"):
            with self.subTest(output=output):
                result = self.invoke(output=output)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("CONTRACT_DIGEST=", result.stdout + result.stderr)
                self.assertEqual(parent.read_bytes(), b"retained bytes\n")

    def test_relocation_creation_order_and_crlf_preserve_identity(self) -> None:
        expected = self.expected(self.headers)
        relocated = self.scratch / "other root"
        reordered = {name: content.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                     for name, content in reversed(self.headers.items())}
        self.populate(relocated, reordered)
        self.assertEqual(self.digest(), expected)
        self.assertEqual(self.digest(relocated), expected)

    def test_every_content_byte_except_crlf_is_significant(self) -> None:
        original = self.headers["cugeo/geometry/cuda/cuda_interop/a.h"]
        baseline = self.digest()
        for content in (original + b" ", original.rstrip(b"\n"), original + b"\r",
                        original.replace(b"a;", b"b;"), original + b"/* comment */\n"):
            with self.subTest(content=content):
                headers = {**self.headers, "cugeo/geometry/cuda/cuda_interop/a.h": content}
                self.populate(self.root, headers)
                actual = self.digest()
                self.assertEqual(actual, self.expected(headers))
                self.assertNotEqual(actual, baseline)

    def test_add_remove_and_rename_headers_change_identity(self) -> None:
        baseline = self.digest()
        name = "cugeo/geometry/cuda/cuda_interop/added.h"
        added = {**self.headers, name: self.headers["cugeo/geometry/cuda/api.h"]}
        self.populate(self.root, added)
        self.assertEqual(self.digest(), self.expected(added))
        self.assertNotEqual(self.digest(), baseline)
        path = self.root / "include" / name
        path.unlink()
        self.assertEqual(self.digest(), baseline)
        original = self.root / "include/cugeo/geometry/cuda/api.h"
        original.rename(path)
        renamed = {key: value for key, value in added.items() if key != "cugeo/geometry/cuda/api.h"}
        self.assertEqual(self.digest(), self.expected(renamed))
        self.assertNotEqual(self.digest(), baseline)
        path.unlink()
        removed = {key: value for key, value in self.headers.items() if key != "cugeo/geometry/cuda/api.h"}
        self.assertEqual(self.digest(), self.expected(removed))
        self.assertNotEqual(self.digest(), baseline)

    def test_utf8_paths_are_framed_and_ordered(self) -> None:
        headers = {**self.headers, "cugeo/geometry/cuda/é space:pipe|.h": b"/* utf8 */\n",
                   "cugeo/geometry/cuda/Z.h": b"", "cugeo/geometry/cuda/aa.h": b""}
        self.populate(self.root, headers)
        self.assertEqual(self.digest(), self.expected(headers))

    def test_current_source_headers_match_independent_digest(self) -> None:
        sdk = ROOT / "backends/cuda"
        headers = {path.relative_to(sdk / "include").as_posix(): path.read_bytes()
                   for path in (sdk / "include/cugeo/geometry/cuda").rglob("*.h")}
        self.assertTrue(headers)
        self.assertEqual(self.digest(sdk), self.expected(headers))

    def test_only_source_public_h_files_participate(self) -> None:
        baseline = self.digest()
        for relative in ("include/cugeo/geometry/cuda/api.hpp", "include/cugeo/geometry/cuda/other.H",
                         "include/cugeo_geometry_execution/private.h", "src/private.h",
                         "cmake/contract_digest.h.in", "generated/cugeo_geometry_cuda/contract_digest.h"):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"ignored\n")
        self.assertEqual(self.digest(), baseline)

    def test_missing_and_empty_input_trees_fail_without_digest(self) -> None:
        self.assertEqual(self.digest(), self.expected(self.headers))
        empty = self.scratch / "empty"
        (empty / "include/cugeo/geometry/cuda").mkdir(parents=True)
        (empty / "include/cugeo/geometry/cuda/only.hpp").write_bytes(b"excluded")
        for root in (self.scratch / "missing", self.scratch, empty):
            with self.subTest(root=root):
                result = self.invoke(root)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("CONTRACT_DIGEST=", result.stdout + result.stderr)

    def test_unrepresentable_names_and_nul_fail_without_digest(self) -> None:
        self.assertEqual(self.digest(), self.expected(self.headers))
        for name, content in (("bad;name.h", b""), ("bad[name.h", b""), ("bad]name.h", b""),
                              ("bad\\name.h", b""), ("bad\rname.h", b""), ("bad\nname.h", b""),
                              ("bad;directory/nested.h", b""), ("nul.h", b"before\x00after")):
            with self.subTest(name=name):
                root = self.scratch / "invalid"
                self.populate(root, {**self.headers, f"cugeo/geometry/cuda/{name}": content})
                result = self.invoke(root)
                shutil.rmtree(root)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("CONTRACT_DIGEST=", result.stdout + result.stderr)

    def test_symlink_inputs_are_rejected(self) -> None:
        self.assertEqual(self.digest(), self.expected(self.headers))
        for target in (self.root / "include/cugeo/geometry/cuda/api.h", self.root / "include/cugeo/geometry/cuda",
                       self.scratch / "missing"):
            with self.subTest(target=target):
                link = self.root / "include/cugeo/geometry/cuda/link.h"
                link.symlink_to(target)
                result = self.invoke()
                link.unlink()
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("CONTRACT_DIGEST=", result.stdout + result.stderr)

    def test_invalid_source_roots_are_rejected(self) -> None:
        self.assertEqual(self.digest(), self.expected(self.headers))
        for name in ("bad;root", "bad[root", "bad]root", "bad\\root", "bad\rroot", "bad\nroot"):
            with self.subTest(name=name):
                root = self.scratch / name
                self.populate(root, self.headers)
                result = self.invoke(root)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("CONTRACT_DIGEST=", result.stdout + result.stderr)

    def test_symlink_include_root_and_output_alias_are_rejected(self) -> None:
        self.assertEqual(self.digest(), self.expected(self.headers))
        alias = self.scratch / "input-alias"
        alias.symlink_to(self.root / "include/cugeo/geometry/cuda")
        result = self.invoke(output=alias / "contract_digest.h")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((alias / "contract_digest.h").exists())
        other = self.scratch / "other-sdk"
        other.mkdir()
        (other / "include").symlink_to(self.root / "include")
        result = self.invoke(other)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("CONTRACT_DIGEST=", result.stdout + result.stderr)

    def test_generated_header_cannot_enter_source_input_tree(self) -> None:
        self.assertEqual(self.digest(), self.expected(self.headers))
        output = self.root / "include/cugeo/geometry/cuda/contract_digest.h"
        result = self.invoke(output=output)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(output.exists())
        self.assertNotIn("CONTRACT_DIGEST=", result.stdout + result.stderr)
        output.write_text("#define CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST \"stale\"\n", encoding="utf-8")
        for destination in (None, self.scratch / "generated/cugeo_geometry_cuda/contract_digest.h"):
            with self.subTest(output=destination):
                result = self.invoke(output=destination)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("CONTRACT_DIGEST=", result.stdout + result.stderr)
                if destination is not None:
                    self.assertFalse(destination.exists())

    def test_project_build_tracks_content_add_remove_and_rename(self) -> None:
        project = self.scratch / "project"
        project.mkdir()
        helper = ROOT / abi_mirrors.contract_inputs()[0]
        (project / "CMakeLists.txt").write_text(
            'cmake_minimum_required(VERSION 3.28)\nproject(contract NONE)\n'
            f'include("{helper}")\n'
            f'cugeo_geometry_cuda_contract_digest("{self.root}" digest inputs)\n'
            'set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${inputs})\n'
            'file(WRITE "${CMAKE_BINARY_DIR}/digest" "${digest}")\n', encoding="utf-8")
        build = self.scratch / "build"
        subprocess.run(["cmake", "-S", str(project), "-B", str(build)], check=True,
                       capture_output=True, text=True, timeout=abi_mirrors.SUBPROCESS_TIMEOUT_SECONDS)
        headers = dict(self.headers)
        self.assertEqual((build / "digest").read_text(), self.expected(headers))
        for action in ("content", "add", "rename", "remove"):
            if action == "content":
                name = next(iter(headers))
                headers[name] += b"\n/* content */\n"
                (self.root / "include" / name).write_bytes(headers[name])
            elif action == "add":
                headers["cugeo/geometry/cuda/added.h"] = b"/* added */\n"
                (self.root / "include/cugeo/geometry/cuda/added.h").write_bytes(headers["cugeo/geometry/cuda/added.h"])
            elif action == "rename":
                headers["cugeo/geometry/cuda/renamed.h"] = headers.pop("cugeo/geometry/cuda/added.h")
                (self.root / "include/cugeo/geometry/cuda/added.h").rename(self.root / "include/cugeo/geometry/cuda/renamed.h")
            else:
                del headers["cugeo/geometry/cuda/renamed.h"]
                (self.root / "include/cugeo/geometry/cuda/renamed.h").unlink()
            with self.subTest(action=action):
                subprocess.run(["cmake", "--build", str(build)], check=True, capture_output=True, text=True,
                               timeout=abi_mirrors.SUBPROCESS_TIMEOUT_SECONDS)
                self.assertEqual((build / "digest").read_text(), self.expected(headers))

    def test_cugeo_geometry_cudf_identity_owns_only_api_header(self) -> None:
        root = self.scratch / "cudf"
        headers = {"cugeo/geometry/cudf/api.h": (ROOT / CUDF_HEADER).read_bytes()}
        self.populate(root, headers)
        output = self.scratch / "generated/cugeo/geometry/cudf/contract_digest.h"
        def digest():
            result = self.invoke(root, output, "cugeo-geometry-cudf")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout, "")
            self.assertEqual(result.stderr, f"CONTRACT_DIGEST={self.expected(headers, 'cugeo_geometry_cudf')}\n")
            return result.stderr
        baseline = digest()
        header_bytes = output.read_bytes()
        timestamp = 1_000_000_000
        os.utime(output, ns=(timestamp, timestamp))
        self.assertEqual(digest(), baseline)
        self.assertEqual(output.read_bytes(), header_bytes)
        self.assertEqual(output.stat().st_mtime_ns, timestamp)
        self.populate(root, {"cugeo/geometry/cudf/arrow_c_abi.h": b"unowned\n"})
        self.assertEqual(digest(), baseline)
        headers["cugeo/geometry/cudf/api.h"] += b"/* changed contract */\n"
        self.populate(root, headers)
        self.assertNotEqual(digest(), baseline)
        headers["cugeo/geometry/cudf/api.h"] = headers["cugeo/geometry/cudf/api.h"].replace(b"\n", b"\r\n")
        self.populate(root, headers)
        digest()
        (root / "include/cugeo/geometry/cudf/api.h").unlink()
        self.assertNotEqual(self.invoke(root, contract="cugeo-geometry-cudf").returncode, 0)


    def test_the_helper_reads_plain_output_under_forced_terminal_color(self) -> None:
        with mock.patch.dict(os.environ, {"CLICOLOR_FORCE": "1"}):
            with abi_mirrors.contract_header(ROOT) as (include, digest):
                self.assertRegex(digest, "^[0-9a-f]{64}$")
                self.assertTrue((include / "cugeo/geometry/cuda/contract_digest.h").is_file())


class AbiMirrorsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="abi-mirrors-"))
        self.addCleanup(shutil.rmtree, self.root)
        self.out = Path(tempfile.mkdtemp(prefix="abi-mirrors-out-"))
        self.addCleanup(shutil.rmtree, self.out)
        self.populate()

    def populate(self, target: Path | None = None) -> None:
        target = target or self.root
        for directory in abi_mirrors.header_dirs():
            shutil.copytree(ROOT / directory, target / directory)
        for path in abi_mirrors.table_paths() + abi_mirrors.contract_inputs() + [
                v[0] for v in abi_mirrors.status_classes.ENUM_INPUTS]:
            (target / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / path, target / path)

    def edit(self, path: str, old: str, new: str) -> None:
        target = self.root / path
        text = target.read_text(encoding="utf-8")
        self.assertEqual(text.count(old), 1, f"{path}: {old!r} is not unique")
        target.write_text(text.replace(old, new), encoding="utf-8")

    def generate(self, *arguments: str, out: Path | None = None) -> dict[str, str]:
        """Run the generator over the copied tree into `out` (default `self.out`); return each output's text."""
        out = out or self.out
        status, output = run(str(out), *arguments, "--root", str(self.root))
        self.assertEqual(status, 0, output)
        return {name: (out / name).read_text(encoding="utf-8") for name in abi_mirrors.output_names()
                if (out / name).is_file()}

    def test_the_repository_headers_render_every_output(self) -> None:
        status, output = run(str(self.out), "--root", str(ROOT))
        self.assertEqual(status, 0, output)
        self.assertEqual(sorted(str(path.relative_to(self.out)) for path in self.out.rglob("*") if path.is_file()),
                         sorted(abi_mirrors.output_names()))

    def test_every_output_but_the_json_starts_with_the_spdx_header(self) -> None:
        status, output = run(str(self.out), "--root", str(ROOT))
        self.assertEqual(status, 0, output)
        names = [name for name in abi_mirrors.output_names() if not name.endswith(".json")]
        self.assertTrue(names)
        for name in names:
            with self.subTest(output=name):
                self.assertTrue((self.out / name).read_text(encoding="utf-8").startswith(
                    "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
                    "// SPDX-License-Identifier: Apache-2.0\n"))

    def test_a_header_comment_moves_only_the_contract_digest(self) -> None:
        before = self.generate()[CUDF_MIRROR]
        header = self.root / CUDF_HEADER
        header.write_bytes(header.read_bytes() + b"\n/* public contract mutation */\n")
        after = self.generate()[CUDF_MIRROR]
        digest = r'b"[0-9a-f]{64}"'
        self.assertNotEqual(re.search(digest, after).group(), re.search(digest, before).group())
        self.assertEqual(re.sub(digest, 'b"digest"', after), re.sub(digest, 'b"digest"', before))

    def test_missing_or_failed_contract_helper_is_refused(self) -> None:
        self.generate()
        helper = self.root / abi_mirrors.contract_inputs()[0]
        original = helper.read_text()
        for content in (None, 'message(FATAL_ERROR "deliberate helper failure")\n',
                        'message(NOTICE "CONTRACT_DIGEST=wrong")\n'):
            with self.subTest(content=content):
                if content is None:
                    helper.unlink()
                else:
                    helper.write_text(content)
                self.assertIn("contract digest helper failed", self.refused())
                helper.write_text(original)

    def test_an_added_header_field_reaches_the_mirror_probe_pins_and_layout_test(self) -> None:
        before = self.generate()
        self.edit(CUDF_HEADER, "    const cugeo_geometry_cudf_allocator *host_allocator;\n",
                  "    const cugeo_geometry_cudf_allocator *host_allocator;\n    uint64_t added_limit_bytes;\n")
        after = self.generate()
        for name in (CUDF_MIRROR, "cugeo_geometry_cudf_layout_probe.c", "cugeo_geometry_cudf_layout_pins.c", "cugeo_geometry_cudf_layout.rs"):
            with self.subTest(output=name):
                self.assertNotEqual(after[name], before[name])
                self.assertIn("added_limit_bytes", after[name])
        context = re.search(r"pub struct CugeoGeometryCudfContextDesc \{(.*?)\n\}", after[CUDF_MIRROR], re.S)
        self.assertIsNotNone(context)
        self.assertIn("pub host_allocator: *const CugeoGeometryCudfAllocator,\n    pub added_limit_bytes: u64,",
                      context.group(1))

    def test_a_deleted_enumerator_leaves_its_enumeration_value_sets(self) -> None:
        before = self.generate()
        for name, listed in ((CUDF_MIRROR, "    CUGEO_GEOMETRY_CUDF_IMPL_WINDOW,\n"),
                             ("cugeo_geometry_cudf_enumerations.hpp", "    CUGEO_GEOMETRY_CUDF_IMPL_WINDOW,\n")):
            with self.subTest(output=name):
                self.assertIn(listed, before[name])
        self.edit(CUDF_HEADER, "    CUGEO_GEOMETRY_CUDF_IMPL_WINDOW = 24,\n", "")
        after = self.generate()
        rust = re.search(r"pub const CUGEO_GEOMETRY_CUDF_STAGE_IMPLEMENTATION_VALUES: &\[u64\] = &\[(.*?)\];",
                         after[CUDF_MIRROR], re.S)
        native = re.search(r"std::array<cugeo_geometry_cudf_stage_implementation, (\d+)> cugeo_geometry_cudf_stage_implementation_values\{(.*?)\};",
                           after["cugeo_geometry_cudf_enumerations.hpp"], re.S)
        self.assertIsNotNone(rust)
        self.assertIsNotNone(native)
        self.assertNotIn("CUGEO_GEOMETRY_CUDF_IMPL_WINDOW", rust.group(1))
        self.assertNotIn("CUGEO_GEOMETRY_CUDF_IMPL_WINDOW", native.group(2))
        self.assertIn("CUGEO_GEOMETRY_CUDF_IMPL_UNIT", rust.group(1))
        self.assertEqual(int(native.group(1)), native.group(2).count("CUGEO_GEOMETRY_CUDF_IMPL_"))

    def test_a_changed_constant_reaches_the_mirror(self) -> None:
        self.assertIn("pub const PROFILE_POSTGIS: u32 = 1;", self.generate()[CUDA_MIRROR])
        self.edit(CUDA_HEADER, "enum { CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS=1 };", "enum { CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS=3 };")
        self.assertIn("pub const PROFILE_POSTGIS: u32 = 3;", self.generate()[CUDA_MIRROR])

    def test_only_the_named_outputs_are_written_and_an_unchanged_output_is_left_alone(self) -> None:
        self.generate(CUDA_MIRROR)
        self.assertEqual([path.name for path in self.out.iterdir()], [CUDA_MIRROR])
        target = self.out / CUDA_MIRROR
        timestamp = 1_000_000_000
        os.utime(target, ns=(timestamp, timestamp))
        self.generate(CUDA_MIRROR)
        self.assertEqual(target.stat().st_mtime_ns, timestamp)
        target.write_text("stale\n", encoding="utf-8")
        self.assertNotEqual(self.generate(CUDA_MIRROR)[CUDA_MIRROR], "stale\n")

    def test_an_unknown_output_name_is_refused(self) -> None:
        self.assertIn("no such output: stray.rs", self.refused("stray.rs"))
        self.assertEqual(list(self.out.iterdir()), [])

    def test_the_depfile_names_every_input(self) -> None:
        depfile = self.out / "abi_mirrors.d"
        self.generate(CUDF_MIRROR, "--depfile", str(depfile))
        lines = depfile.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], f"{(self.out / CUDF_MIRROR).resolve()}: \\")
        named = {line.strip().rstrip("\\").strip() for line in lines[1:]}
        for path in [CUDF_HEADER, CUDA_HEADER, FRAGMENT_HEADER, *abi_mirrors.table_paths(),
                     *abi_mirrors.contract_inputs(), *(v[0] for v in abi_mirrors.status_classes.ENUM_INPUTS)]:
            with self.subTest(path=path):
                self.assertIn(str(self.root / path), named)
        for module in ("abi_mirrors.py", "abi_model.py", "abi_rust.py", "abi_probes.py", "status_classes.py"):
            with self.subTest(module=module):
                self.assertIn(str(ROOT / "tools" / module), named)
        self.assertIn(str(self.root / "backends/cuda/include/cugeo/geometry/cuda"), named)

    def refused(self, *arguments: str) -> str:
        status, output = run(str(self.out), *arguments, "--root", str(self.root))
        self.assertEqual(status, 2, output)
        return output

    def fresh(self) -> None:
        shutil.rmtree(self.root)
        self.root.mkdir()
        self.populate()

    def refuses(self, cases) -> None:
        """Each of `cases` is refused on its own copy of the headers, which the generator accepts unedited."""
        self.generate()
        for case, header, old, new, refusal in cases:
            with self.subTest(case=case):
                self.fresh()
                self.edit(header, old, new)
                self.assertIn(refusal, self.refused())

    def test_each_construct_the_generator_does_not_model_exactly_is_refused_first_quarter(self) -> None:
        self.refuses(REFUSED_HEADERS[:len(REFUSED_HEADERS) // 4])

    def test_each_construct_the_generator_does_not_model_exactly_is_refused_second_quarter(self) -> None:
        self.refuses(REFUSED_HEADERS[len(REFUSED_HEADERS) // 4:len(REFUSED_HEADERS) // 2])

    def test_each_construct_the_generator_does_not_model_exactly_is_refused_third_quarter(self) -> None:
        self.refuses(REFUSED_HEADERS[len(REFUSED_HEADERS) // 2:3 * len(REFUSED_HEADERS) // 4])

    def test_each_construct_the_generator_does_not_model_exactly_is_refused_fourth_quarter(self) -> None:
        self.refuses(REFUSED_HEADERS[3 * len(REFUSED_HEADERS) // 4:])

    def test_an_attribute_on_a_typedef_outside_the_header_set_is_refused(self) -> None:
        (self.root / "backends/cuda/include/added_foreign.h").write_text(
            "#include <stdint.h>\ntypedef uint64_t added_word __attribute__((aligned(4)));\n", encoding="utf-8")
        self.edit(CUDA_HEADER, IDENTITY_END,
                  IDENTITY_END + '\n#include "added_foreign.h"\ntypedef struct { added_word added; } cugeo_geometry_cuda_added_desc;')
        self.assertIn("added_word: attribute cursor kinds", self.refused())

    def test_a_qualifier_in_a_typedef_outside_the_header_set_is_refused(self) -> None:
        for case, foreign, refusal in (
                ("a volatile bracket", "typedef void (*added_fn)(int values[volatile 2]);",
                 "added_fn: type void (*)(int *volatile): volatile is not mirrored"),
                ("an atomic bracket", "typedef void (*added_fn)(int *values[_Atomic 2]);",
                 "added_fn.values: _Atomic in a parameter declaration is not mirrored"),
                ("a volatile pointee", "typedef volatile int added_word;\ntypedef void (*added_fn)(added_word *);",
                 "cugeo_geometry_cuda_added_desc.added: type added_fn: volatile is not mirrored")):
            with self.subTest(case=case):
                self.fresh()
                (self.root / "backends/cuda/include/added_foreign.h").write_text(foreign + "\n",
                                                                                      encoding="utf-8")
                self.edit(CUDA_HEADER, IDENTITY_END,
                          IDENTITY_END + '\n#include "added_foreign.h"\ntypedef struct { added_fn added; } '
                                         "cugeo_geometry_cuda_added_desc;")
                self.assertIn(refusal, self.refused())

    def test_constants_keep_their_c_values_and_types(self) -> None:
        self.edit(CUDA_HEADER, "#include <stdint.h>",
                  "#include <stdint.h>\n#include <stddef.h>\n#define CUGEO_GEOMETRY_CUDA_ADDED_MINUS (-1)\n"
                  "#define CUGEO_GEOMETRY_CUDA_ADDED_UNSIGNED 0xFFFFFFFFu\n#define CUGEO_GEOMETRY_CUDA_ADDED_TOP 0xFFFFFFFFFFFFFFFFull\n"
                  "#define CUGEO_GEOMETRY_CUDA_ADDED_NARROWED ((uint64_t)(((__uint128_t)1 << 64) + 5))\n"
                  "#define CUGEO_GEOMETRY_CUDA_ADDED_WIDE_SMALL ((uint64_t)5)\n#define CUGEO_GEOMETRY_CUDA_ADDED_SIZE ((size_t)5)\n"
                  "#define CUGEO_GEOMETRY_CUDA_ADDED_BYTE ((int8_t)-1)\n#define CUGEO_GEOMETRY_CUDA_ADDED_LONG (-5L)\n"
                  "#define CUGEO_GEOMETRY_CUDA_ADDED_SHORT ((unsigned short)5)\n"
                  "typedef uint64_t cugeo_geometry_cuda_added_top;\nenum { CUGEO_GEOMETRY_CUDA_ADDED_ENUM_TOP = 0xFFFFFFFFFFFFFFFFull };\n"
                  "typedef int32_t cugeo_geometry_cuda_added_signed;\n"
                  "enum { CUGEO_GEOMETRY_CUDA_ADDED_ENUM_SIGNED = -1, CUGEO_GEOMETRY_CUDA_ADDED_ENUM_PEER = 5 };\n"
                  "typedef uint32_t cugeo_geometry_cuda_added_unsigned;\nenum { CUGEO_GEOMETRY_CUDA_ADDED_ENUM_UNSIGNED = 5 };")
        raw = self.generate()[CUDA_MIRROR]
        for constant in ("pub const ADDED_MINUS: i32 = -1;", "pub const ADDED_UNSIGNED: u32 = 4294967295;",
                         "pub const ADDED_TOP: u64 = 18446744073709551615;", "pub const ADDED_NARROWED: u64 = 5;",
                         "pub const ADDED_WIDE_SMALL: u64 = 5;", "pub const ADDED_SIZE: usize = 5;",
                         "pub const ADDED_BYTE: i8 = -1;", "pub const ADDED_LONG: i64 = -5;",
                         "pub const ADDED_SHORT: u16 = 5;",
                         "pub const ADDED_ENUM_TOP: u64 = 18446744073709551615;",
                         "pub const ADDED_ENUM_SIGNED: i32 = -1;", "pub const ADDED_ENUM_PEER: i32 = 5;",
                         "pub const ADDED_ENUM_UNSIGNED: u32 = 5;"):
            self.assertIn(constant, raw)

    def test_an_enumeration_takes_the_type_of_its_carrier(self) -> None:
        self.edit(CUDA_HEADER, CONTEXT_RELEASE,
                  CONTEXT_RELEASE + "\ntypedef uint8_t cugeo_geometry_cuda_added_byte;\n"
                  "enum { CUGEO_GEOMETRY_CUDA_ADDED_BYTE_A = 1, CUGEO_GEOMETRY_CUDA_ADDED_BYTE_B = 255 };\n"
                  "typedef int16_t cugeo_geometry_cuda_added_short;\nenum { CUGEO_GEOMETRY_CUDA_ADDED_SHORT_A = -2 };\n"
                  "typedef uint64_t cugeo_geometry_cuda_added_wide;\nenum { CUGEO_GEOMETRY_CUDA_ADDED_WIDE_A = 4 };\n"
                  "typedef int32_t cugeo_geometry_cuda_added_word;\nenum cugeo_geometry_cuda_added_tagged { CUGEO_GEOMETRY_CUDA_ADDED_TAGGED_A = 5 };\n"
                  "typedef struct { cugeo_geometry_cuda_added_byte state; cugeo_geometry_cuda_added_wide argument; } cugeo_geometry_cuda_added_desc;")
        raw = self.generate()[CUDA_MIRROR]
        for declaration in ("pub const ADDED_BYTE_A: u8 = 1;", "pub const ADDED_BYTE_B: u8 = 255;",
                            "pub const ADDED_SHORT_A: i16 = -2;", "pub const ADDED_WIDE_A: u64 = 4;",
                            "pub const ADDED_TAGGED_A: i32 = 5;", "pub state: u8,\n    pub argument: u64,"):
            self.assertIn(declaration, raw)

    def test_an_enumeration_without_a_fixed_width_carrier_is_refused(self) -> None:
        no_carrier = "the enumeration of CUGEO_GEOMETRY_CUDA_ADDED_A has no carrier"
        not_fixed = ("the carrier of the enumeration of CUGEO_GEOMETRY_CUDA_ADDED_A, is no typedef of one of int8_t, int16_t, "
                     "int32_t, int64_t, uint8_t, uint16_t, uint32_t, uint64_t")
        enumeration = "enum { CUGEO_GEOMETRY_CUDA_ADDED_A = 1 };"
        for case, header, old, new, refusal in (
                ("a function before it", CUDA_HEADER, CONTEXT_RELEASE, CONTEXT_RELEASE + "\n" + enumeration,
                 no_carrier),
                ("the first declaration of a header", COMMON_HEADER, "#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_COMMON_H\n",
                 "#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_COMMON_H\n" + enumeration + "\n", no_carrier),
                ("a declaration between a carrier and its enumeration", WKB_HEADER,
                 "typedef uint8_t cugeo_geometry_cuda_wkb_row_status;\n",
                 "typedef uint8_t cugeo_geometry_cuda_wkb_row_status;\nstruct cugeo_geometry_cuda_added;\n",
                 "the enumeration of CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL has no carrier"),
                ("a carrier at the end of another owned header", COMMON_HEADER,
                 "#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_COMMON_H\n",
                 '#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_COMMON_H\n#include "cugeo/geometry/cuda/added_carrier.h"\n' + enumeration
                 + "\n", no_carrier),
                ("an unsigned int carrier", CUDA_HEADER, CONTEXT_RELEASE,
                 CONTEXT_RELEASE + "\ntypedef unsigned int cugeo_geometry_cuda_added_word;\n" + enumeration, not_fixed),
                ("a size_t carrier", CUDA_HEADER, CONTEXT_RELEASE,
                 CONTEXT_RELEASE + "\n#include <stddef.h>\ntypedef size_t cugeo_geometry_cuda_added_word;\n" + enumeration, not_fixed),
                ("a carrier over another carrier", CUDA_HEADER, CONTEXT_RELEASE,
                 CONTEXT_RELEASE + "\ntypedef cugeo_geometry_cuda_status cugeo_geometry_cuda_added_word;\n" + enumeration, not_fixed),
                ("a struct typedef", CUDA_HEADER, IDENTITY_END, IDENTITY_END + "\n" + enumeration, not_fixed),
                ("a value outside its carrier", CUDA_HEADER, CONTEXT_RELEASE,
                 CONTEXT_RELEASE + "\ntypedef int8_t cugeo_geometry_cuda_added_word;\nenum { CUGEO_GEOMETRY_CUDA_ADDED_A = 128 };",
                 "CUGEO_GEOMETRY_CUDA_ADDED_A = 128 does not fit i8, the type of its carrier")):
            with self.subTest(case=case):
                self.fresh()
                (self.root / "backends/cuda/include/cugeo/geometry/cuda/added_carrier.h").write_text(
                    "#include <stdint.h>\ntypedef uint32_t cugeo_geometry_cuda_added_word;\n", encoding="utf-8")
                self.edit(header, old, new)
                output = self.refused()
                self.assertIn(refusal, output)
                if "carrier" in refusal and "does not fit" not in refusal:
                    lines = (self.root / header).read_text(encoding="utf-8").splitlines()
                    anchor = "CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL" if "WKB_ROW_NULL" in refusal else enumeration
                    line = next(number for number, text in enumerate(lines, 1)
                                if text.startswith("enum") and anchor in "\n".join(lines[number - 1:number + 1]))
                    self.assertIn(f"{header}:{line}: ", output)

    def test_the_probe_prints_each_constant_as_its_c_value(self) -> None:
        self.edit(CUDF_HEADER, "#define CUGEO_GEOMETRY_CUDF_DIGEST_SHA256 1u",
                  "#define CUGEO_GEOMETRY_CUDF_DIGEST_SHA256 1u\n#define CUGEO_GEOMETRY_CUDF_ADDED_MINUS (-1)\n"
                  "#define CUGEO_GEOMETRY_CUDF_ADDED_LOWEST (-9223372036854775807LL - 1)\n"
                  "#define CUGEO_GEOMETRY_CUDF_ADDED_TOP 0xFFFFFFFFFFFFFFFFull\n#define CUGEO_GEOMETRY_CUDF_ADDED_BYTE ((int8_t)-5)\n"
                  "typedef int16_t cugeo_geometry_cudf_added_signed;\nenum { CUGEO_GEOMETRY_CUDF_ADDED_NEGATIVE = -2, CUGEO_GEOMETRY_CUDF_ADDED_PEER = 3 };")
        self.generate()
        probe = self.out / abi_mirrors.CUGEO_GEOMETRY_CUDF.probe.source
        includes = [f"-I{self.root / directory}" for directory in abi_mirrors.CUGEO_GEOMETRY_CUDF.probe.include_dirs]
        staging = self.enterContext(abi_mirrors.contract_header(self.root))
        includes.append(f"-I{staging[0]}")
        cudf_staging = self.enterContext(abi_mirrors.contract_header(self.root, "cugeo-geometry-cudf"))
        includes.append(f"-I{cudf_staging[0]}")
        expected = {"CUGEO_GEOMETRY_CUDF_ADDED_MINUS": "-1", "CUGEO_GEOMETRY_CUDF_ADDED_LOWEST": "-9223372036854775808",
                    "CUGEO_GEOMETRY_CUDF_ADDED_TOP": "18446744073709551615", "CUGEO_GEOMETRY_CUDF_ADDED_BYTE": "-5",
                    "CUGEO_GEOMETRY_CUDF_ADDED_NEGATIVE": "-2", "CUGEO_GEOMETRY_CUDF_ADDED_PEER": "3", "CUGEO_GEOMETRY_CUDF_DIGEST_SHA256": "1"}
        for compiler, flags in abi_mirrors.CUGEO_GEOMETRY_CUDF.probe.variants:
            with self.subTest(compiler=compiler, flags=flags):
                binary = self.out / "probe"
                subprocess.run([compiler, *flags, "-Wall", "-Wextra", "-Werror", *includes, str(probe), "-o",
                                str(binary)], check=True, timeout=abi_mirrors.SUBPROCESS_TIMEOUT_SECONDS)
                printed = dict(line.split()[1:] for line in subprocess.run(
                    [str(binary)], check=True, capture_output=True, text=True,
                    timeout=abi_mirrors.SUBPROCESS_TIMEOUT_SECONDS).stdout.splitlines()
                    if line.startswith("C "))
                self.assertEqual({name: printed.get(name) for name in expected}, expected)
        pins = self.out / abi_mirrors.CUGEO_GEOMETRY_CUDF.pins
        subprocess.run(["cc", "-std=c11", "-pedantic-errors", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                        *includes, str(pins)], check=True, timeout=abi_mirrors.SUBPROCESS_TIMEOUT_SECONDS)

    def test_array_and_function_parameters_are_pointers(self) -> None:
        self.edit(CUDA_HEADER, "cugeo_geometry_cuda_build_info(cugeo_geometry_cuda_provider provider, cugeo_geometry_cuda_build_info_t*, cugeo_geometry_cuda_diagnostic*);",
                  "cugeo_geometry_cuda_build_info(cugeo_geometry_cuda_provider provider, cugeo_geometry_cuda_build_info_t[1], cugeo_geometry_cuda_diagnostic*);")
        self.edit(CUDF_HEADER, CUDF_CONTEXT,
                  CUDF_CONTEXT + "\ntypedef void (*cugeo_geometry_cudf_added_fn)(const int values[4], uint8_t bytes[], int g(void));\n"
                  "typedef void (*cugeo_geometry_cudf_added_bracket_fn)(const int values[const 4], uint8_t bytes[restrict 2], "
                  "uint32_t words[static 3]);")
        rendered = self.generate()
        raw = rendered[CUDA_MIRROR]
        self.assertIn("pub type BuildInfoFn = unsafe extern \"C\" fn(u32, *mut BuildInfo, *mut Diagnostic) -> i32;",
                      raw)
        mirror = rendered[CUDF_MIRROR]
        self.assertIn("pub type CugeoGeometryCudfAddedFn = unsafe extern \"C\" fn(\n    values: *const i32,\n    bytes: *mut u8,\n"
                      "    g: Option<unsafe extern \"C\" fn() -> i32>,\n);", mirror)
        self.assertIn("pub type CugeoGeometryCudfAddedBracketFn =\n    unsafe extern \"C\" fn(values: *const i32, bytes: *mut u8, "
                      "words: *mut u32);", mirror)

    def test_a_parse_target_other_than_lp64_is_refused(self) -> None:
        (self.root / "model").mkdir()
        (self.root / "model/model.h").write_text("typedef struct { long word; void *pointer; } model_desc;\n",
                                                 encoding="utf-8")
        spec = abi_mirrors.HeaderSet(name="model", entry=("model.h",), include_dirs=("model",), owned=("model",),
                                     cuda_handles=None, skip_macros=frozenset(), rust=None,
                                     probe=abi_mirrors.CUGEO_GEOMETRY_CUDF.probe, pins=None)
        clang = abi_mirrors.Clang()
        for case, target, refusal in (
                ("LP64", "x86_64-unknown-linux-gnu", None),
                ("LP64 on another architecture", "aarch64-unknown-linux-gnu", None),
                ("ILP32", "i686-unknown-linux-gnu", "int 4, long 4, long long 8, void * 4"),
                ("LLP64", "x86_64-pc-windows-msvc", "int 4, long 4, long long 8, void * 8")):
            arguments = {"BINDGEN_EXTRA_CLANG_ARGS": f"--target={target} -ffreestanding"}
            with self.subTest(case=case), mock.patch.dict(os.environ, arguments):
                parser = abi_mirrors.Parser(clang, self.root, spec)
                if refusal is None:
                    self.assertEqual([struct.size for struct in parser.parse().structs], [16])
                    continue
                with self.assertRaises(abi_mirrors.GenerationError) as raised:
                    parser.parse()
                self.assertIn(f"the parse target is not LP64 (sizes in bytes: {refusal})", str(raised.exception))

    def test_an_allowed_attribute_spelled_through_a_macro_is_refused(self) -> None:
        (self.root / "backends/cuda/include/added_foreign.h").write_text(
            "#define ADDED_NONNULL __attribute__((nonnull))\n", encoding="utf-8")
        self.edit(CUDA_HEADER, CONTEXT_RELEASE,
                  '#include "added_foreign.h"\n' + CONTEXT_RELEASE.replace(");", ") ADDED_NONNULL;"))
        self.assertIn("cugeo_geometry_cuda_context_release: attributes ['cursor kind 400'] on an entry point", self.refused())

    def test_entry_point_attributes_that_leave_the_abi_alone_are_mirrored(self) -> None:
        before = self.generate()[CUDA_MIRROR]
        for case, attributes in (("nonnull", "__attribute__((nonnull))"),
                                 ("nonnull with an index", "__attribute__((nonnull(1)))"),
                                 ("warn_unused_result", "__attribute__((warn_unused_result))"),
                                 ("reserved spelling", "__attribute__((__warn_unused_result__, __nonnull__))"),
                                 ("deprecated", '__attribute__((deprecated("use another")))'),
                                 ("several", "__attribute__((nonnull)) __attribute__((deprecated))")):
            with self.subTest(case=case):
                self.fresh()
                self.edit(CUDA_HEADER, CONTEXT_RELEASE, CONTEXT_RELEASE.replace(");", f") {attributes};"))
                after = self.generate()[CUDA_MIRROR]
                digest = r'b"[0-9a-f]{64}\\0"'
                self.assertNotEqual(re.search(digest, after).group(), re.search(digest, before).group())
                self.assertEqual(re.sub(digest, 'b"digest"', after), re.sub(digest, 'b"digest"', before))

    def test_a_derived_default_is_refused(self) -> None:
        with mock.patch.dict(abi_mirrors.CUGEO_GEOMETRY_CUDF.rust.derives, {"CugeoGeometryCudfBytes": ("Default",)}):
            self.assertIn("CugeoGeometryCudfBytes: Default is generated", self.refused())

    def test_an_unusable_libclang_is_refused(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()
        text = self.root / "libclang.so"
        text.write_text("not a library\n", encoding="utf-8")
        for case, library, refusal in (("empty directory", empty, "libclang not found"),
                                       ("not a library", text, "cannot load libclang"),
                                       ("another library", loaded_libc(), "lacks clang_createIndex")):
            with self.subTest(case=case), mock.patch.dict(os.environ, {"LIBCLANG_PATH": str(library)}):
                self.assertIn(refusal, self.refused())

    def test_a_libclang_numbered_otherwise_is_refused(self) -> None:
        for case, name, value, refusal in (
                ("calling convention", "CALLING_CONVENTION_C", 2, "CALLING_CONVENTION_C is 1, not 2"),
                ("visibility", "VISIBILITY_DEFAULT", 1, "VISIBILITY_DEFAULT is 3, not 1"),
                ("linkage", "LINKAGE_EXTERNAL", 2, "LINKAGE_EXTERNAL is 4, not 2"),
                ("hidden visibility", "VISIBILITY_DEFAULT", 1, "hidden visibility is 1, the value of the default"),
                ("internal linkage", "LINKAGE_EXTERNAL", 2, "internal linkage is 2, the value of the default"),
                ("visibility attribute", "VISIBILITY_ATTR", 418, "VISIBILITY_ATTR is [417], not [418]"),
                ("unexposed attribute", "UNEXPOSED_ATTR", 401, "UNEXPOSED_ATTR is [400], not [401]"),
                ("cursor kind", "FIELD_DECL", 7, "FIELD_DECL is 6, not 7"),
                ("type kind", "T_POINTER", 102, "T_POINTER is 101, not 102"),
                ("builtin type", "BUILTINS", {**abi_libclang.BUILTINS, 9: "i32"}, "unsigned int is i32, not u32"),
                ("signed plain char", "BUILTINS", {**abi_libclang.BUILTINS, 13: "u32"}, "char is u32, not c_char"),
                ("unsigned plain char", "BUILTINS", {**abi_libclang.BUILTINS, 4: "u32"},
                 "char under -funsigned-char is u32, not c_char"),
                ("inclusion directive", "INCLUSION_DIRECTIVE", 504, "INCLUSION_DIRECTIVE is 503, not 504"),
                ("macro expansion", "MACRO_EXPANSION", 501, "MACRO_EXPANSION is 502, not 501"),
                ("typedef type", "T_TYPEDEF", 108, "T_TYPEDEF is 107, not 108"),
                ("elaborated type", "T_ELABORATED", 120, "T_ELABORATED is 119, not 120"),
                ("incomplete array", "T_INCOMPLETE_ARRAY", 115, "T_INCOMPLETE_ARRAY is 114, not 115"),
                ("unprototyped function", "T_FUNCTION_NO_PROTO", 111, "T_FUNCTION_NO_PROTO is 110, not 111"),
                ("atomic type", "T_ATOMIC", 178, "T_ATOMIC is 177, not 178"),
                ("integer evaluation", "EVAL_INT", 2,
                 "EVAL_INT is 1, not 2; a floating constant's evaluation is 2, the value of the default"),
                ("error severity", "DIAGNOSTIC_ERROR", 4, "DIAGNOSTIC_ERROR is 3, not 4"),
                ("warning severity", "DIAGNOSTIC_ERROR", 2, "a warning's severity is 2, not below DIAGNOSTIC_ERROR 2"),
                ("reference range end", "LAST_REF", 42, "reference kind 43 is outside the reference range 40..42"),
                ("reference range start", "FIRST_REF", 1,
                 "declaration or preprocessing kind 2 is inside the reference range 1..51"),
                ("expression range start", "FIRST_EXPR", 107,
                 "expression kind 106 is outside the expression range 107..199"),
                ("expression range end", "LAST_EXPR", 400,
                 "attribute kind 400 is inside the expression range 100..400"),
                ("attribute range end", "LAST_ATTR", 600,
                 "declaration or preprocessing kind 503 is inside the attribute range 400..600"),
                ("attribute range start", "FIRST_ATTR", 418, "VISIBILITY_ATTR is [], not [417]")):
            with self.subTest(case=case), mock.patch.object(abi_libclang, name, value):
                self.assertIn("does not number its API as the generator reads it: ", self.refused())
                self.assertIn(refusal, self.refused())

    def test_a_libclang_that_hides_its_calibration_declarations_is_refused(self) -> None:
        with mock.patch.object(abi_mirrors.Clang, "file_of", lambda clang, cursor: ""):
            self.assertIn("does not expose the calibration declarations", self.refused())

    def test_a_libclang_that_spells_bracket_qualifiers_otherwise_is_refused(self) -> None:
        spelling = abi_mirrors.Clang.text

        def without_qualifiers(clang, value):
            return spelling(clang, value).replace("volatile", "").replace("_Atomic", "")

        with mock.patch.object(abi_mirrors.Clang, "text", without_qualifiers):
            output = self.refused()
        self.assertIn("an array parameter with a volatile bracket is spelled 'int[ 2]', without 'volatile'", output)
        self.assertIn("an atomic field is spelled '(int)', without '_Atomic'", output)

    def test_a_libclang_that_spells_function_type_attributes_otherwise_is_refused(self) -> None:
        spelling = abi_mirrors.Clang.text

        def without_attributes(clang, value):
            return spelling(clang, value).replace("__attribute__", "")

        with mock.patch.object(abi_mirrors.Clang, "text", without_attributes):
            self.assertIn("a noreturn function type is spelled", self.refused())

    def test_a_parse_libclang_cannot_start_is_refused(self) -> None:
        with mock.patch.dict(os.environ, {"BINDGEN_EXTRA_CLANG_ARGS": "-std=c99999"}):
            self.assertIn("could not parse the headers", self.refused())

    def test_a_libclang_without_resource_headers_or_cc_is_refused(self) -> None:
        library = abi_mirrors.Clang().path
        copy = self.root / "lib" / Path(library).name
        copy.parent.mkdir()
        shutil.copy2(os.path.realpath(library), copy)
        environment = {"LIBCLANG_PATH": str(copy), "PATH": str(self.root / "lib")}
        (self.root / "lib/cmake").symlink_to(shutil.which("cmake"))
        with mock.patch.dict(os.environ, environment):
            os.environ.pop("BINDGEN_EXTRA_CLANG_ARGS", None)
            self.assertIn("libclang has no resource headers and cc is unavailable", self.refused())

    def test_rendered_outputs_carry_no_ownership_lines(self) -> None:
        rendered = self.generate()
        self.assertEqual(sorted(rendered), sorted(abi_mirrors.output_names()))
        for name, text in rendered.items():
            with self.subTest(output=name):
                self.assertIsNone(re.search(r"^\W*(Owns|Does not own|Layer):", text, re.M))


if __name__ == "__main__":
    unittest.main()
