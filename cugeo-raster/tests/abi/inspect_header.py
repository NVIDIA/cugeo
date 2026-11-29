#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inventory the concrete records and function names in cugeo/raster/raster.h.

The header intentionally keeps public records simple: one named field per
declaration and no anonymous/nested records. Reject syntax outside that subset
instead of silently omitting it from the ABI layout probe.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import importlib
import json
import pathlib
import re
import shutil
import sys
import tempfile


SPDX_HEADER = (
    "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
    "// SPDX-License-Identifier: Apache-2.0",
    "",
)
COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
RECORD = re.compile(
    r"typedef\s+struct\s+(cugeo_raster_[A-Za-z0-9_]+)\s*\{(.*?)\}"
    r"\s*(cugeo_raster_[A-Za-z0-9_]+)\s*;",
    re.DOTALL,
)
ENUM = re.compile(
    r"typedef\s+enum\s+(cugeo_raster_[A-Za-z0-9_]+)\s*\{(.*?)\}"
    r"\s*(cugeo_raster_[A-Za-z0-9_]+)\s*;",
    re.DOTALL,
)
FIELD = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]+\])?\s*$")
FUNCTION = re.compile(
    r"\bCUGEO_RASTER_API\b[^;{}]*?\b(cugeo_raster_[a-z][A-Za-z0-9_]*)\s*\(",
    re.DOTALL,
)
FUNCTION_DECLARATION = re.compile(
    r"^(?!typedef\b)(?P<prefix>[A-Za-z_][A-Za-z0-9_ \t*]*?)"
    r"(?P<name>cugeo_raster_[a-z][A-Za-z0-9_]*)\s*"
    r"\((?P<parameters>[^;{}]*)\)\s*;",
    re.MULTILINE,
)
RUST_FUNCTION = re.compile(
    r"#\[no_mangle\]\s*(?:#\[[^\n]*\]\s*)*"
    r"pub\s+(?:unsafe\s+)?extern\s+\"C\"\s+fn\s+"
    r"(cugeo_raster_[A-Za-z0-9_]+)"
)


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from build_support.python_sources import python_modules


def clean_header(path: pathlib.Path) -> str:
    return COMMENT.sub("", path.read_text(encoding="utf-8"))


def typed_records(header: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Return each public record with its ordered field names and C types."""
    result: list[tuple[str, list[tuple[str, str]]]] = []
    for match in RECORD.finditer(header):
        tag, body, alias = match.groups()
        if tag != alias:
            raise ValueError(f"record tag {tag} does not match typedef {alias}")
        fields: list[tuple[str, str]] = []
        for declaration in body.split(";"):
            declaration = " ".join(declaration.split())
            if not declaration:
                continue
            if any(token in declaration for token in ("{", "}", ",", "#")):
                raise ValueError(
                    f"unsupported declaration in {alias}: {declaration!r}"
                )
            field = FIELD.search(declaration)
            if field is None:
                raise ValueError(
                    f"cannot identify field in {alias}: {declaration!r}"
                )
            base = normalize_space(declaration[:field.start(1)])
            suffix = "".join(declaration[field.end(1):].split())
            fields.append((field.group(1), base + suffix))
        if not fields:
            raise ValueError(f"concrete record {alias} has no fields")
        result.append((alias, fields))
    if not result:
        raise ValueError("no concrete cugeo_raster records found")
    return result


def records(header: str) -> list[tuple[str, list[str]]]:
    return [(name, [field for field, _ in fields]) for name, fields in typed_records(header)]


def enums(header: str) -> list[tuple[str, list[str]]]:
    result: list[tuple[str, list[str]]] = []
    for match in ENUM.finditer(header):
        tag, body, alias = match.groups()
        if tag != alias:
            raise ValueError(f"enum tag {tag} does not match typedef {alias}")
        enumerators: list[str] = []
        for declaration in body.split(","):
            declaration = " ".join(declaration.split())
            if not declaration:
                continue
            name = re.match(r"([A-Z][A-Z0-9_]*)\b", declaration)
            if name is None:
                raise ValueError(
                    f"cannot identify enumerator in {alias}: {declaration!r}"
                )
            enumerators.append(name.group(1))
        if not enumerators:
            raise ValueError(f"public enum {alias} has no enumerators")
        result.append((alias, enumerators))
    if not result:
        raise ValueError("no public cugeo_raster enums found")
    return result


def normalize_space(value: str) -> str:
    value = " ".join(value.split())
    value = re.sub(r"\s*\(\s*", "(", value)
    value = re.sub(r"\s*\)\s*", ")", value)
    value = re.sub(r"\s*,\s*", ", ", value)
    value = re.sub(r"\s*\*\s*", " *", value)
    return value.strip()


def signatures(header: str) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    for match in FUNCTION_DECLARATION.finditer(header):
        prefix = normalize_space(match.group("prefix"))
        name = match.group("name")
        parameters = normalize_space(match.group("parameters"))
        result.append((name, f"{prefix} {name}({parameters});"))
    names = set(FUNCTION.findall(header))
    parsed_names = {name for name, _ in result}
    if names != parsed_names:
        missing = sorted(names - parsed_names)
        extra = sorted(parsed_names - names)
        raise ValueError(
            f"function declaration parser mismatch: missing={missing}, extra={extra}"
        )
    return sorted(result)


def emit_layout_probe(header: str) -> None:
    print("\n".join(SPDX_HEADER))
    print("/* Generated by tests/abi/inspect_header.py; do not edit. */")
    print("#include <stddef.h>")
    print("#include <stdio.h>")
    print('#include "cugeo/raster/raster.h"')
    print("#if defined(__cplusplus)")
    print("#define ABI_ALIGNOF(type) alignof(type)")
    print("#else")
    print("#define ABI_ALIGNOF(type) _Alignof(type)")
    print("#endif")
    print("int main(void) {")
    print(
        '  printf("platform pointer=%zu size_t=%zu uintptr_t=%zu\\n", '
        "sizeof(void *), sizeof(size_t), sizeof(uintptr_t));"
    )
    for record, fields in records(header):
        print(
            f'  printf("{record} size=%zu align=%zu", '
            f"sizeof({record}), (size_t)ABI_ALIGNOF({record}));"
        )
        for field in fields:
            print(
                f'  printf(" {field}=%zu", '
                f"offsetof({record}, {field}));"
            )
        print('  printf("\\n");')
    print("  return 0;")
    print("}")


def emit_constants_probe(header: str) -> None:
    print("\n".join(SPDX_HEADER))
    print("/* Generated by tests/abi/inspect_header.py; do not edit. */")
    print("#include <stddef.h>")
    print("#include <stdio.h>")
    print('#include "cugeo/raster/raster.h"')
    print("#if defined(__cplusplus)")
    print("#define ABI_ALIGNOF(type) alignof(type)")
    print("#else")
    print("#define ABI_ALIGNOF(type) _Alignof(type)")
    print("#endif")
    print("int main(void) {")
    print(
        '  printf("CUGEO_RASTER_ABI_VERSION=%llu\\n", '
        "(unsigned long long)CUGEO_RASTER_ABI_VERSION);"
    )
    print(
        '  printf("CUGEO_RASTER_ERROR_MESSAGE_CAPACITY=%llu\\n", '
        "(unsigned long long)CUGEO_RASTER_ERROR_MESSAGE_CAPACITY);"
    )
    for enum_name, enumerators in enums(header):
        print(
            f'  printf("{enum_name} size=%zu align=%zu", '
            f"sizeof({enum_name}), (size_t)ABI_ALIGNOF({enum_name}));"
        )
        for enumerator in enumerators:
            print(
                f'  printf(" {enumerator}=%lld", '
                f"(long long){enumerator});"
            )
        print('  printf("\\n");')
    public_flags = list(
        dict.fromkeys(
            re.findall(
                r"\b(?:CUGEO_RASTER_COMPOSITE_PRODUCT_[A-Z0-9_]+|"
                r"CUGEO_RASTER_IMAGE_(?:REDUCED_RESOLUTION|MASK|TILED|HOST_READ_SUPPORTED)|"
                r"CUGEO_RASTER_CONVERSION_[A-Z0-9_]+|"
                r"CUGEO_RASTER_READ_DEFAULT_MEMORY_BUDGET_BYTES)\b",
                header,
            )
        )
    )
    if not public_flags:
        raise ValueError("no public flag constants found")
    for flag in public_flags:
        print(
            f'  printf("{flag}=%llu\\n", '
            f"(unsigned long long){flag});"
        )
    print("  return 0;")
    print("}")


def emit_signatures(header: str) -> None:
    for _, declaration in signatures(header):
        print(declaration)


def emit_signature_probe(snapshot: pathlib.Path) -> None:
    declarations = [
        line.strip()
        for line in snapshot.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    parsed: list[tuple[str, str]] = []
    for declaration in declarations:
        match = FUNCTION_DECLARATION.fullmatch(declaration)
        if match is None:
            raise ValueError(f"invalid signature snapshot line: {declaration!r}")
        name = match.group("name")
        expected = declaration.replace(name, f"abi_expected_{name}", 1)
        parsed.append((name, expected))
    print("\n".join(SPDX_HEADER))
    print("/* Generated by tests/abi/inspect_header.py; do not edit. */")
    print('#include "cugeo/raster/raster.h"')
    print("#if defined(__cplusplus)")
    print("#include <type_traits>")
    print('extern "C" {')
    for _, declaration in parsed:
        print(declaration)
    print("}")
    for name, _ in parsed:
        print(
            f"static_assert(std::is_same<decltype(&{name}), "
            f"decltype(&abi_expected_{name})>::value, \"{name} signature\");"
        )
    print("#else")
    for _, declaration in parsed:
        print(declaration)
    for name, _ in parsed:
        print(
            "_Static_assert(__builtin_types_compatible_p("
            f"__typeof__(&{name}), __typeof__(&abi_expected_{name})), "
            f'"{name} signature");'
        )
    print("#endif")
    print("int main(void) { return 0; }")


def emit_symbols(header: str) -> None:
    for name in sorted(set(FUNCTION.findall(header))):
        print(name)


def emit_rust_symbols(paths: list[pathlib.Path]) -> None:
    names: set[str] = set()
    for path in paths:
        names.update(RUST_FUNCTION.findall(path.read_text(encoding="utf-8")))
    if not names:
        raise ValueError("no exported Rust C functions found")
    for name in sorted(names):
        print(name)


def mirror_inputs(header_path: pathlib.Path):
    root = header_path.resolve().parents[3]
    inventory = dict(records(clean_header(header_path)))
    mirrors = json.loads((root / "tests/abi/mirrors.json").read_text())
    if inventory.keys() != mirrors.keys():
        raise ValueError("header/mirror record inventory mismatch")
    lines = (root / "tests/abi/snapshots/layout-lp64.txt").read_text().splitlines()
    if lines.pop(0) != "platform pointer=8 size_t=8 uintptr_t=8":
        raise ValueError("mirror checks require the LP64 layout pin")
    layouts = {}
    for line in lines:
        name, *values = line.split()
        if name in layouts or name not in inventory:
            raise ValueError(f"duplicate or unrecognized layout record: {name}")
        pairs = [value.split("=") for value in values]
        if [key for key, _ in pairs] != ["size", "align", *inventory[name]]:
            raise ValueError(f"layout fields differ from header: {name}")
        layouts[name] = {key: int(value) for key, value in pairs}
    if layouts.keys() != inventory.keys():
        raise ValueError("missing layout records")
    for name, bindings in mirrors.items():
        if set(bindings) != {"rust", "ctypes"} or not bindings["rust"]:
            raise ValueError(f"missing or unrecognized mirror languages: {name}")
    return root, inventory, mirrors, layouts


def rust_mirror_sources(inventory, mirrors, layouts):
    sources = {}
    seen = set()
    for record, bindings in mirrors.items():
        fields = inventory[record]
        for binding in bindings["rust"]:
            if binding in seen:
                raise ValueError(f"duplicate Rust mirror: {binding}")
            seen.add(binding)
            owner, name = binding.split(":")
            body = sources.setdefault(owner, [])
            body.append(f"    let _ = |{name} {{ " +
                        ", ".join(f"{field}: _" for field in fields) +
                        f" }}: {name}| ();")
            for key, value in layouts[record].items():
                expr = (f"size_of::<{name}>()" if key == "size" else
                        f"align_of::<{name}>()" if key == "align" else
                        f"offset_of!({name}, {key})")
                body.append(f'    assert_eq!({expr}, {value}, "{name}.{key}");')
    return {owner: "\n".join([
        *SPDX_HEADER,
        "// Generated by tests/abi/inspect_header.py; do not edit.",
        "#[test]", "fn abi_mirror_layouts() {",
        "    use std::mem::{align_of, offset_of, size_of};",
        *body, "}", "",
    ]) for owner, body in sources.items()}


def check_ctypes_mirrors(root, inventory, mirrors, layouts):
    with tempfile.TemporaryDirectory(prefix="cugeo-raster-abi-python-") as temporary:
        sources = python_modules(root)
        for name, source in sources.items():
            destination = pathlib.Path(temporary, *name.split("."))
            destination = (destination / "__init__.py" if source.name == "__init__.py"
                           else destination.with_suffix(".py"))
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        sys.path.insert(0, temporary)
        try:
            inspect_ctypes_mirrors(sources, inventory, mirrors, layouts)
        finally:
            sys.path.remove(temporary)


def inspect_ctypes_mirrors(sources, inventory, mirrors, layouts):
    discovered = set()
    for module_name in sorted(sources):
        module = importlib.import_module(module_name)
        discovered.update(value for value in vars(module).values()
                          if isinstance(value, type) and issubclass(value, ct.Structure))
    checked = set()
    for record, bindings in mirrors.items():
        for binding in bindings["ctypes"]:
            module, name = binding.split(":")
            cls = getattr(importlib.import_module(module), name)
            if cls in checked or cls not in discovered:
                raise ValueError(f"duplicate or unrecognized ctypes mirror: {binding}")
            checked.add(cls)
            if sorted(field[0] for field in cls._fields_) != sorted(inventory[record]):
                raise ValueError(f"ctypes field inventory mismatch: {binding}")
            actual = {"size": ct.sizeof(cls), "align": ct.alignment(cls)}
            actual.update((field, getattr(cls, field).offset) for field in inventory[record])
            for key, expected in layouts[record].items():
                if actual[key] != expected:
                    raise ValueError(f"{binding}.{key}: {actual[key]} != C layout {expected}")
    if checked != discovered or not checked:
        raise ValueError(f"ctypes mirror inventory mismatch: {discovered - checked}")
    print(f"ctypes layouts passed: {len(checked)} mirrors")


def mirror_mode(mode: str, header_path: pathlib.Path) -> None:
    root, inventory, mirrors, layouts = mirror_inputs(header_path)
    sources = rust_mirror_sources(inventory, mirrors, layouts)
    generated = root / "tests/abi/generated"
    if mode == "mirror-generate":
        generated.mkdir(exist_ok=True)
    expected_paths = set()
    for owner, source in sources.items():
        path = generated / (owner.removesuffix(".rs").replace("/", "_") + ".rs")
        expected_paths.add(path)
        if mode == "mirror-generate":
            path.write_text(source)
        elif not path.is_file() or path.read_text() != source:
            raise ValueError(f"stale generated Rust layout guard: {path.name}")
    if mode == "mirror-generate":
        for stale in set(generated.glob("*.rs")) - expected_paths:
            stale.unlink()
    if set(generated.glob("*.rs")) != expected_paths:
        raise ValueError("unexpected generated Rust layout guards")
    if mode == "mirror-check":
        check_ctypes_mirrors(root, inventory, mirrors, layouts)
    elif mode == "mirror-tests":
        from tests.api.inspect_public_api import checked_rust_source

        module_paths = {}

        def visit(name, path):
            path = checked_rust_source(path, root)
            if name in module_paths or path in module_paths.values():
                raise ValueError(f"cyclic or duplicate mirror module: {path}")
            module_paths[name] = path
            for literal, child in re.findall(r'#\[path = "([^"\n]+)"\]\s*mod (\w+);', path.read_text()):
                visit(name + "::" + child, path.parent / literal)

        visit("ffi", root / "src/ffi/mod.rs")
        test_names = []
        for owner in sorted(sources):
            logical_owner = owner
            if not owner.startswith("src/"):
                matches = [name for name, path in module_paths.items()
                           if path.resolve() == (root / owner).resolve()]
                if len(matches) != 1:
                    raise ValueError(f"missing or ambiguous mirror module: {owner}")
                logical_owner = "src/" + matches[0].replace("::", "/") + ".rs"
            test_names.append(logical_owner.removeprefix("src/").removesuffix(".rs").replace("/", "::") +
                  "::abi_mirror_layouts: test")
        print("\n".join(sorted(test_names)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=(
            "mirror-generate",
            "mirror-check",
            "mirror-tests",
            "constants-probe",
            "layout-probe",
            "signature-probe",
            "signatures",
            "symbols",
            "rust-symbols",
        ),
    )
    parser.add_argument("paths", type=pathlib.Path, nargs="+")
    args = parser.parse_args()
    try:
        if args.mode.startswith("mirror-"):
            if len(args.paths) != 1:
                parser.error(f"{args.mode} accepts exactly one header")
            mirror_mode(args.mode, args.paths[0])
        elif args.mode == "rust-symbols":
            emit_rust_symbols(args.paths)
        elif args.mode == "signature-probe":
            if len(args.paths) != 1:
                parser.error("signature-probe accepts exactly one snapshot")
            emit_signature_probe(args.paths[0])
        else:
            if len(args.paths) != 1:
                parser.error(f"{args.mode} accepts exactly one header")
            header = clean_header(args.paths[0])
            if args.mode == "layout-probe":
                emit_layout_probe(header)
            elif args.mode == "constants-probe":
                emit_constants_probe(header)
            elif args.mode == "signatures":
                emit_signatures(header)
            else:
                emit_symbols(header)
    except (ValueError, KeyError, AttributeError, TypeError) as error:
        print(f"ABI inventory error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
