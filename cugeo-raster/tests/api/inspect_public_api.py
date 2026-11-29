#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Emit deterministic inventories of the supported Rust and Python surfaces.

This deliberately uses the language sources rather than importing ``cugeo.raster``
or loading ``libcugeo_raster``.  The API inventory must work in a default host
checkout where optional CUDA libraries are unavailable.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_support.python_sources import python_modules


TOKEN = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|::|->|=>|[^\s]")
RUST_RAW_STRING = re.compile(r'(?:br|cr|r)(#*)"')
RUST_INCLUDE = re.compile(r'^\s*include!\("([^"\n]+)"\);\s*$', re.MULTILINE)


class InventoryError(ValueError):
    """A controlled failure for syntax the static inventory cannot prove."""


def rust_tokens(source: str) -> list[str]:
    """Tokenize enough Rust to inspect declarations, ignoring comments/literals."""
    out: list[str] = []
    index = 0
    state = "code"
    block_depth = 0
    while index < len(source):
        char = source[index]
        pair = source[index : index + 2]
        if state == "line_comment":
            if char == "\n":
                state = "code"
            index += 1
            continue
        if state == "block_comment":
            if pair == "/*":
                block_depth += 1
                index += 2
            elif pair == "*/":
                block_depth -= 1
                index += 2
                if block_depth == 0:
                    state = "code"
            else:
                index += 1
            continue
        if state in {"string", "char"}:
            delimiter = '"' if state == "string" else "'"
            if char == "\\":
                index += 2
            elif char == delimiter:
                state = "code"
                index += 1
            else:
                index += 1
            continue
        if pair == "//":
            state = "line_comment"
            index += 2
            continue
        if pair == "/*":
            state = "block_comment"
            block_depth = 1
            index += 2
            continue
        raw_string = RUST_RAW_STRING.match(source, index)
        if raw_string is not None:
            end_marker = '"' + raw_string.group(1)
            end = source.find(end_marker, raw_string.end())
            if end == -1:
                raise InventoryError("unterminated Rust raw string literal")
            end += len(end_marker)
            out.append(source[index:end])
            index = end
            continue
        if char == '"':
            end = index + 1
            closed = False
            while end < len(source):
                if source[end] == "\\":
                    end += 2
                elif source[end] == '"':
                    end += 1
                    closed = True
                    break
                else:
                    end += 1
            if not closed:
                raise InventoryError("unterminated Rust string literal")
            out.append(source[index:end])
            index = end
            continue
        # Lifetimes are tokenized as punctuation plus an identifier. Character
        # literals always have a closing quote within the next few bytes.
        if char == "'" and "'" in source[index + 1 : index + 8]:
            state = "char"
            index += 1
            continue
        match = TOKEN.match(source, index)
        if match:
            out.append(match.group(0))
            index = match.end()
        else:
            index += 1
    if state not in {"code", "line_comment"}:
        raise InventoryError(f"unterminated Rust {state.replace('_', ' ')}")
    return out


def matching(tokens: list[str], start: int, opening: str, closing: str) -> int:
    depth = 0
    for index in range(start, len(tokens)):
        if tokens[index] == opening:
            depth += 1
        elif tokens[index] == closing:
            depth -= 1
            if depth == 0:
                return index
    raise ValueError(f"unclosed {opening!r} token")


def top_level_segments(tokens: list[str], separator: str = ",") -> list[list[str]]:
    segments: list[list[str]] = []
    start = 0
    depth = 0
    for index, token in enumerate(tokens):
        if token in "({[<":
            depth += 1
        elif token in ")}]>":
            depth -= 1
        elif token == separator and depth == 0:
            segments.append(tokens[start:index])
            start = index + 1
    segments.append(tokens[start:])
    return [segment for segment in segments if segment]


@dataclass
class Definition:
    kind: str
    name: str
    declared_public: bool = True
    members: set[tuple[str, str, str, bool]] = field(default_factory=set)
    alias_targets: list[tuple[tuple[str, ...], str]] = field(default_factory=list)


@dataclass(frozen=True)
class ImplBlock:
    target: tuple[str, ...]
    gate: str
    members: frozenset[tuple[str, str, str, bool]]


@dataclass
class ModuleSurface:
    definitions: dict[str, Definition] = field(default_factory=dict)
    uses: list[tuple[str, str, str, str]] = field(default_factory=list)
    imports: list[tuple[str, str, str, str]] = field(default_factory=list)
    impls: list[ImplBlock] = field(default_factory=list)
    public_modules: set[str] = field(default_factory=set)
    declared_modules: set[str] = field(default_factory=set)
    gates: dict[tuple[str, str], str] = field(default_factory=dict)
    source_paths: dict[str, str] = field(default_factory=dict)


def merge_cfg(*gates: str) -> str:
    flattened: list[str] = []
    for gate in gates:
        if not gate:
            continue
        if gate.startswith("all(") and gate.endswith(")"):
            flattened.extend(split_cfg_arguments(gate[4:-1]))
        else:
            flattened.append(gate)
    present = list(dict.fromkeys(flattened))
    present = [
        gate
        for gate in present
        if not any(
            other != gate
            and conjunction_implies(other, gate)
            and (not conjunction_implies(gate, other) or other < gate)
            for other in present
        )
    ]
    if not present:
        return ""
    if len(present) == 1:
        return present[0]
    return f"all({','.join(present)})"


def split_cfg_arguments(value: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    quoted = False
    escaped = False
    for index, char in enumerate(value):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(value[start:index])
            start = index + 1
    parts.append(value[start:])
    return parts


def conjunction_atoms(gate: str) -> frozenset[str]:
    """Return exact conjuncts without distributing `any`/`not` expressions."""
    if gate.startswith("all(") and gate.endswith(")"):
        atoms: set[str] = set()
        for argument in split_cfg_arguments(gate[4:-1]):
            atoms.update(conjunction_atoms(argument))
        return frozenset(atoms)
    if gate.startswith("cfg(all(") and gate.endswith("))"):
        inner = gate[len("cfg(all(") : -2]
        return frozenset(f"cfg({argument})" for argument in split_cfg_arguments(inner))
    return frozenset((gate,))


def conjunction_implies(stronger: str, weaker: str) -> bool:
    """Prove implication only for explicit conjunctions of opaque cfg atoms."""
    return conjunction_atoms(weaker).issubset(conjunction_atoms(stronger))


def alternative_cfg(*gates: str) -> str:
    present = list(dict.fromkeys(gate for gate in gates if gate))
    if len(present) != len(gates):
        raise InventoryError("duplicate public definitions require explicit cfg gates")
    return present[0] if len(present) == 1 else f"any({','.join(present)})"


def union_cfg(gates: list[str]) -> str:
    if any(not gate for gate in gates):
        return ""
    present = sorted(set(gates))
    present = [
        gate
        for gate in present
        if not any(
            other != gate
            and conjunction_implies(gate, other)
            and (not conjunction_implies(other, gate) or other < gate)
            for other in present
        )
    ]
    return present[0] if len(present) == 1 else f"any({','.join(present)})"


def is_plain_pub(tokens: list[str], index: int) -> bool:
    return tokens[index] == "pub" and (index + 1 >= len(tokens) or tokens[index + 1] != "(")


def cfg_suffix(gate: str) -> str:
    return f" [{gate}]" if gate else ""


def leading_attributes(tokens: list[str]) -> tuple[str, list[str]]:
    cfg = ""
    remaining = tokens
    while len(remaining) >= 2 and remaining[:2] == ["#", "["]:
        end = matching(remaining, 1, "[", "]")
        attribute = remaining[2:end]
        cfg = merge_cfg(cfg, public_attribute_cfg(attribute, "public item"))
        remaining = remaining[end + 1 :]
    return cfg, remaining


def public_attribute_cfg(attribute: list[str], context: str) -> str:
    if not attribute:
        return ""
    if attribute[0] == "cfg":
        return "".join(attribute)
    if attribute[0] in {"macro_export", "path"}:
        raise InventoryError(f"unsupported {context} attribute: {''.join(attribute)}")
    if attribute[0] == "cfg_attr":
        if len(attribute) < 4 or attribute[1] != "(":
            raise InventoryError(f"malformed {context} cfg_attr: {''.join(attribute)}")
        end = matching(attribute, 1, "(", ")")
        if end != len(attribute) - 1:
            raise InventoryError(f"malformed {context} cfg_attr: {''.join(attribute)}")
        arguments = top_level_segments(attribute[2:end])
        if len(arguments) < 2:
            raise InventoryError(f"malformed {context} cfg_attr: {''.join(attribute)}")
        # The first argument is only the selection predicate. Attribute payloads
        # after it are recursively inspected, so an innocently named cfg key or
        # string is not confused with a syntax-affecting nested attribute.
        dangerous = {
            payload[0]
            for payload in arguments[1:]
            if payload and payload[0] in {"cfg", "path", "macro_export"}
        }
        for payload in arguments[1:]:
            if payload and payload[0] == "cfg_attr":
                try:
                    public_attribute_cfg(payload, context)
                except InventoryError:
                    dangerous.add("cfg_attr")
        if dangerous:
            raise InventoryError(
                f"unsupported syntax-affecting {context} cfg_attr: {''.join(attribute)}"
            )
    return ""


def next_identifier(tokens: list[str], start: int) -> tuple[str, int]:
    qualifiers = {"async", "const", "default", "extern", "safe", "unsafe"}
    index = start
    while index < len(tokens):
        token = tokens[index]
        if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", token) and token not in qualifiers:
            return token, index
        index += 1
    raise ValueError("declaration lacks an identifier")


def use_exports(tokens: list[str]) -> list[tuple[str, str, str]]:
    """Return (origin module, source name, exported name) for use trees."""
    if tokens and tokens[-1] == ";":
        tokens = tokens[:-1]
    if "*" in tokens:
        raise InventoryError("glob public re-exports are unsupported")
    if "{" in tokens:
        brace = tokens.index("{")
        end = matching(tokens, brace, "{", "}")
        if end != len(tokens) - 1 or "{" in tokens[brace + 1 : end]:
            raise InventoryError("nested public re-export trees are unsupported")
        prefix = [part for part in tokens[:brace] if part != "::"]
        origin = use_origin(prefix)
        exports: list[tuple[str, str, str]] = []
        for segment in top_level_segments(tokens[brace + 1 : end]):
            if "::" in segment:
                raise InventoryError("nested public re-export entries are unsupported")
            if "as" in segment:
                source = segment[segment.index("as") - 1]
                exported = segment[segment.index("as") + 1]
            else:
                identifiers = [part for part in segment if re.fullmatch(r"[A-Za-z_]\w*", part)]
                if not identifiers:
                    continue
                source = exported = identifiers[-1]
            exports.append((origin, source, exported))
        return exports
    identifiers = [part for part in tokens if re.fullmatch(r"[A-Za-z_]\w*", part)]
    if not identifiers:
        return []
    source = exported = identifiers[-1]
    if "as" in tokens:
        source = tokens[tokens.index("as") - 1]
        exported = tokens[tokens.index("as") + 1]
    source_index = tokens.index("as") - 1 if "as" in tokens else max(
        index for index, token in enumerate(tokens) if token == source
    )
    return [(use_origin(tokens[:source_index]), source, exported)]


def use_origin(prefix: list[str]) -> str:
    return "::".join(part for part in prefix if part != "::")


def body_end(tokens: list[str], start: int) -> tuple[int | None, int]:
    index = start
    nesting = 0
    while index < len(tokens):
        token = tokens[index]
        if token in "(<[":
            nesting += 1
        elif token in ")>]":
            nesting -= 1
        elif nesting == 0 and token == ";":
            return None, index
        elif nesting == 0 and token == "{":
            return index, matching(tokens, index, "{", "}")
        index += 1
    return None, len(tokens) - 1


def type_alias_path(tokens: list[str]) -> tuple[str, ...] | None:
    """Return a simple nominal path prefix from a type alias RHS."""
    if not tokens or tokens[0] in {"&", "(", "[", "*", "!", "impl", "dyn"}:
        return None
    end = len(tokens)
    for marker in ("<", "where"):
        if marker in tokens:
            end = min(end, tokens.index(marker))
    path = tokens[:end]
    if not path:
        return None
    if path[0] == "::":
        path = path[1:]
    if not path or any(
        token != "::" and not re.fullmatch(r"[A-Za-z_]\w*", token)
        for token in path
    ):
        return None
    if any(path[index] == path[index + 1] == "::" for index in range(len(path) - 1)):
        return None
    identifiers = tuple(token for token in path if token != "::")
    return identifiers or None


def top_level_marker_indices(tokens: list[str], marker: str) -> list[int]:
    """Return marker positions outside nested Rust delimiters."""
    indices: list[int] = []
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{", ">": "<"}
    for index, token in enumerate(tokens):
        if token in "([{<":
            stack.append(token)
        elif token in pairs:
            if not stack or stack.pop() != pairs[token]:
                raise InventoryError(f"unbalanced Rust delimiter {token!r}")
        elif token == marker and not stack:
            indices.append(index)
    if stack:
        raise InventoryError(f"unclosed Rust delimiter {stack[-1]!r}")
    return indices


def inherent_impl_target(header: list[str]) -> tuple[str, ...] | None:
    """Return an inherent impl's nominal target, or None for a trait impl."""
    cursor = 0
    if header and header[0] == "<":
        generic_end = matching(header, 0, "<", ">")
        # A leading qualified type starts ``<Type as Trait>::Assoc`` rather
        # than declaring impl generics. It is not a nominal inherent target,
        # but retaining it in the clause lets the validation below fail closed.
        if generic_end + 1 == len(header) or header[generic_end + 1] != "::":
            cursor = generic_end + 1

    clause = header[cursor:]
    where_indices = top_level_marker_indices(clause, "where")
    if len(where_indices) > 1:
        raise InventoryError("ambiguous inherent impl where clause")
    if where_indices:
        clause = clause[:where_indices[0]]
    if not clause:
        raise InventoryError("cannot resolve inherent impl target")

    # Only a top-level `for` in the target clause separates a trait from its
    # implementing type. HRTBs in impl generics, target generic arguments, or
    # the where clause are not trait-impl separators.
    if top_level_marker_indices(clause, "for"):
        return None

    generic_start = next(
        (index for index, token in enumerate(clause) if token == "<"),
        len(clause),
    )
    if generic_start < len(clause):
        generic_end = matching(clause, generic_start, "<", ">")
        if generic_end != len(clause) - 1:
            raise InventoryError("ambiguous inherent impl target")
    path = clause[:generic_start]
    if path and path[0] == "::":
        path = path[1:]
    if not path or len(path) % 2 == 0:
        raise InventoryError("cannot resolve inherent impl target")
    for index, token in enumerate(path):
        if index % 2 == 0:
            if not re.fullmatch(r"[A-Za-z_]\w*", token):
                raise InventoryError("cannot resolve inherent impl target")
        elif token != "::":
            raise InventoryError("ambiguous inherent impl target")
    return tuple(path[::2])


def named_fields(tokens: list[str]) -> set[tuple[str, str, str, bool]]:
    fields: set[tuple[str, str, str, bool]] = set()
    for segment in top_level_segments(tokens):
        gate, segment = leading_attributes(segment)
        if not segment or not is_plain_pub(segment, 0) or ":" not in segment:
            continue
        colon = segment.index(":")
        names = [part for part in segment[:colon] if re.fullmatch(r"[A-Za-z_]\w*", part)]
        if names:
            fields.add(("field", names[-1], gate, False))
    return fields


def tuple_fields(tokens: list[str]) -> set[tuple[str, str, str, bool]]:
    fields: set[tuple[str, str, str, bool]] = set()
    for index, segment in enumerate(top_level_segments(tokens)):
        gate, segment = leading_attributes(segment)
        if segment and is_plain_pub(segment, 0):
            fields.add(("field", str(index), gate, False))
    return fields


def enum_members(tokens: list[str]) -> set[tuple[str, str, str, bool]]:
    members: set[tuple[str, str, str, bool]] = set()
    for segment in top_level_segments(tokens):
        gate, segment = leading_attributes(segment)
        identifiers = [part for part in segment if re.fullmatch(r"[A-Za-z_]\w*", part)]
        if not identifiers:
            continue
        # Attributes, including cfg, precede the actual variant. The final
        # identifier before a payload/discriminant is the variant spelling.
        stop = min((segment.index(mark) for mark in ("(", "{", "=") if mark in segment), default=len(segment))
        heads = [part for part in segment[:stop] if re.fullmatch(r"[A-Za-z_]\w*", part)]
        if not heads:
            continue
        variant = heads[-1]
        members.add(("variant", variant, gate, False))
        if "{" in segment:
            start = segment.index("{")
            end = matching(segment, start, "{", "}")
            for field_tokens in top_level_segments(segment[start + 1 : end]):
                field_gate, field_tokens = leading_attributes(field_tokens)
                if ":" in field_tokens:
                    members.add(("variant-field", f"{variant}.{field_tokens[field_tokens.index(':') - 1]}", merge_cfg(gate, field_gate), False))
        elif "(" in segment:
            start = segment.index("(")
            end = matching(segment, start, "(", ")")
            count = len(top_level_segments(segment[start + 1 : end]))
            for field_index in range(count):
                members.add(("variant-field", f"{variant}.{field_index}", gate, False))
    return members


def callable_declaration(tokens: list[str], cursor: int) -> tuple[str, str] | None:
    saw_const = False
    while cursor < len(tokens):
        if tokens[cursor] in {"async", "default", "unsafe"}:
            cursor += 1
            continue
        if tokens[cursor] == "const":
            saw_const = True
            cursor += 1
            continue
        if tokens[cursor] == "extern":
            cursor += 1
            if cursor < len(tokens) and tokens[cursor].startswith('"'):
                cursor += 1
            continue
        break
    if cursor >= len(tokens):
        return None
    if tokens[cursor] == "fn":
        kind = "method"
        name, _ = next_identifier(tokens, cursor + 1)
    elif tokens[cursor] == "type":
        kind = "associated-type"
        name, _ = next_identifier(tokens, cursor + 1)
    elif saw_const and re.fullmatch(r"[A-Za-z_]\w*", tokens[cursor]):
        kind = "associated-const"
        name = tokens[cursor]
    else:
        return None
    return kind, name


def callable_members(
    tokens: list[str], *, trait: bool = False, from_impl: bool = False
) -> set[tuple[str, str, str, bool]]:
    members: set[tuple[str, str, str, bool]] = set()
    index = 0
    depth = 0
    pending_cfg = ""
    while index < len(tokens):
        token = tokens[index]
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
        if depth == 0 and index + 1 < len(tokens) and tokens[index:index + 2] == ["#", "["]:
            end = matching(tokens, index + 1, "[", "]")
            attribute = tokens[index + 2:end]
            pending_cfg = merge_cfg(
                pending_cfg, public_attribute_cfg(attribute, "public member")
            )
            index = end + 1
            continue
        is_public = is_plain_pub(tokens, index)
        cursor = index + 1 if is_public else index
        if depth == 0 and (trait or is_public):
            declaration = callable_declaration(tokens, cursor)
            if declaration is not None:
                kind, name = declaration
                members.add((kind, name, pending_cfg, from_impl))
                pending_cfg = ""
        if depth == 0 and token not in {"#", "[", "]"} and not (trait or is_public):
            pending_cfg = ""
        index += 1
    return members


def checked_rust_source(path: Path, root: Path) -> Path:
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise InventoryError(f"symlink Rust source path: {path}")
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise InventoryError(f"escaping Rust source path: {path}")
    if not resolved.is_file():
        raise InventoryError(f"missing Rust source path: {path}")
    return resolved


def rust_module_directory(path: Path) -> Path:
    return path.parent if path.name in {"lib.rs", "mod.rs"} else path.with_suffix("")


def rust_source_with_includes(
    path: Path, root: Path, seen: frozenset[Path] = frozenset(),
    module_directory: Path | None = None,
) -> str:
    checked_rust_source(path, root)
    resolved = path.resolve()
    if resolved in seen:
        raise InventoryError(f"cyclic Rust include involving {path}")
    if not seen:
        module_directory = rust_module_directory(resolved)
    source = path.read_text(encoding="utf-8")
    if seen:
        tokens = rust_tokens(source)
        if any(
            tokens[index:index + 3] == ["#", "[", "path"]
            for index in range(len(tokens) - 2)
        ):
            raise InventoryError(f"path attribute in included Rust fragment: {path}")

        for index, token in enumerate(tokens):
            if token != "mod":
                continue
            name_index = index + 1
            if tokens[name_index:name_index + 2] == ["r", "#"]:
                name_index += 2
            if (
                name_index + 1 < len(tokens)
                and re.fullmatch(r"[A-Za-z_]\w*", tokens[name_index])
                and tokens[name_index + 1] == ";"
                and resolved.parent != module_directory
            ):
                raise InventoryError(f"file module in included Rust fragment has a different source directory: {path}")

    def expand(match: re.Match[str]) -> str:
        included = checked_rust_source(path.parent / match.group(1), root)
        return rust_source_with_includes(included, root, seen | {resolved}, module_directory)

    return RUST_INCLUDE.sub(expand, source)


def rust_included_sources(path: Path, root: Path, seen: frozenset[Path] = frozenset()) -> set[Path]:
    """Return local source fragments textually owned by ``path``.

    An ``include!`` fragment is part of its including module, not a second Rust
    module.  Keeping that distinction here lets the inventory follow purely
    mechanical source decomposition without inventing duplicate module stems.
    """
    resolved = checked_rust_source(path, root)
    if resolved in seen:
        raise InventoryError(f"cyclic Rust include involving {path}")
    source = path.read_text(encoding="utf-8")
    included_sources: set[Path] = set()
    for match in RUST_INCLUDE.finditer(source):
        included = checked_rust_source(path.parent / match.group(1), root)
        included_sources.add(included)
        included_sources.update(rust_included_sources(included, root, seen | {resolved}))
    return included_sources


def inspect_rust_module(path: Path, root: Path) -> ModuleSurface:
    tokens = rust_tokens(rust_source_with_includes(path, root))
    surface = ModuleSurface()
    index = 0
    pending_cfg = ""
    pending_path = None
    while index < len(tokens):
        if index + 1 < len(tokens) and tokens[index : index + 2] == ["#", "["]:
            end = matching(tokens, index + 1, "[", "]")
            attribute = tokens[index + 2 : end]
            if attribute and attribute[0] == "path":
                if pending_path is not None or len(attribute) != 3 or attribute[1] != "=":
                    raise InventoryError(f"{path}: duplicate or malformed module path")
                literal = attribute[2]
                if not re.fullmatch(r'"[A-Za-z0-9_./-]+"', literal):
                    raise InventoryError(f"{path}: module path must be a bounded literal")
                pending_path = literal[1:-1]
                index = end + 1
                continue
            try:
                pending_cfg = merge_cfg(
                    pending_cfg, public_attribute_cfg(attribute, "public declaration")
                )
            except InventoryError as error:
                raise InventoryError(f"{path}: {error}") from error
            index = end + 1
            continue
        if pending_path is not None and tokens[index] not in {"mod", "pub", "#"}:
            raise InventoryError(f"{path}: path attribute requires a file module")
        if tokens[index] == "use":
            end = index + 1
            depth = 0
            while end < len(tokens):
                depth += tokens[end] in "({[<"
                depth -= tokens[end] in ")}]>"
                if tokens[end] == ";" and depth == 0:
                    break
                end += 1
            imports = use_exports(tokens[index + 1 : end + 1])
            surface.imports.extend((*imported, pending_cfg) for imported in imports)
            pending_cfg = ""
            index = end + 1
            continue
        if tokens[index] == "pub" and index + 1 < len(tokens):
            kind_index = index + 1
            # pub(crate), pub(super), and pub(in ...) are implementation
            # visibility, not client-addressable API.
            if tokens[kind_index] == "(":
                index = matching(tokens, kind_index, "(", ")") + 1
                continue
            callable = callable_declaration(tokens, kind_index)
            declared_name = ""
            if callable is not None:
                callable_kind, declared_name = callable
                kind = {"method": "fn", "associated-const": "const", "associated-type": "type"}[callable_kind]
            else:
                kind = tokens[kind_index] if kind_index < len(tokens) else ""
            if pending_path is not None and kind != "mod":
                raise InventoryError(f"{path}: path attribute requires a file module")
            if kind == "use":
                end = kind_index + 1
                depth = 0
                while end < len(tokens):
                    depth += tokens[end] in "({[<"
                    depth -= tokens[end] in ")}]>"
                    if tokens[end] == ";" and depth == 0:
                        break
                    end += 1
                exports = use_exports(tokens[kind_index + 1 : end + 1])
                surface.uses.extend((*export, pending_cfg) for export in exports)
                surface.imports.extend((*export, pending_cfg) for export in exports)
                pending_cfg = ""
                index = end + 1
                continue
            if kind in {"mod", "struct", "union", "enum", "trait", "type", "const", "static", "fn"}:
                if pending_path is not None and kind != "mod":
                    raise InventoryError(f"{path}: path attribute requires a file module")
                if declared_name:
                    name = declared_name
                    name_index = tokens.index(name, kind_index)
                else:
                    name, name_index = next_identifier(tokens, kind_index + 1)
                brace, end = body_end(tokens, name_index + 1)
                if kind == "mod":
                    if brace is not None:
                        raise InventoryError(f"{path}: inline public module {name!r} is unsupported")
                    if name in surface.declared_modules and (pending_path is not None or name in surface.source_paths):
                        raise InventoryError(f"{path}: ambiguous declared module {name!r}")
                    surface.public_modules.add(name)
                    surface.declared_modules.add(name)
                    surface.gates[("mod", name)] = pending_cfg
                    if pending_path is not None:
                        surface.source_paths[name] = pending_path
                        pending_path = None
                definition = Definition(kind, name)
                if kind == "type" and "=" in tokens[name_index + 1 : end]:
                    equal = tokens.index("=", name_index + 1, end)
                    alias_path = type_alias_path(tokens[equal + 1 : end])
                    if alias_path is not None:
                        definition.alias_targets.append((alias_path, pending_cfg))
                if kind == "struct" and brace is None and "(" in tokens[name_index + 1 : end]:
                    tuple_start = tokens.index("(", name_index + 1, end)
                    tuple_end = matching(tokens, tuple_start, "(", ")")
                    definition.members |= tuple_fields(tokens[tuple_start + 1 : tuple_end])
                if brace is not None:
                    body = tokens[brace + 1 : end]
                    if kind in {"struct", "union"}:
                        definition.members |= named_fields(body)
                    elif kind == "enum":
                        definition.members |= enum_members(body)
                    elif kind == "trait":
                        definition.members |= callable_members(body, trait=True)
                definition.members = {
                    (member_kind, member_name, merge_cfg(pending_cfg, member_gate), from_impl)
                    for member_kind, member_name, member_gate, from_impl in definition.members
                }
                old_gate = surface.gates.get(("definition", name), "")
                if name in surface.definitions and surface.definitions[name].declared_public:
                    existing = surface.definitions[name]
                    if existing.kind != kind:
                        raise InventoryError(f"{path}: conflicting public definitions for {name!r}")
                    pending_cfg = alternative_cfg(old_gate, pending_cfg)
                existing_members = surface.definitions.get(name, Definition(kind, name)).members
                existing_aliases = surface.definitions.get(
                    name, Definition(kind, name)
                ).alias_targets
                definition.members |= existing_members
                definition.alias_targets.extend(existing_aliases)
                surface.definitions[name] = definition
                surface.gates[("definition", name)] = pending_cfg
                pending_cfg = ""
                index = end + 1
                continue
            raise InventoryError(f"{path}: unsupported public declaration near {tokens[index:index + 8]}")
        if tokens[index] == "impl":
            impl_cfg = pending_cfg
            pending_cfg = ""
            brace, end = body_end(tokens, index + 1)
            if brace is not None:
                header = tokens[index + 1 : brace]
                try:
                    target = inherent_impl_target(header)
                except InventoryError as error:
                    raise InventoryError(f"{path}: {error}") from error
                if target is not None:
                    members = {
                        (kind, name, merge_cfg(impl_cfg, member_cfg), from_impl)
                        for kind, name, member_cfg, from_impl in callable_members(
                            tokens[brace + 1 : end], from_impl=True
                        )
                    }
                    surface.impls.append(
                        ImplBlock(target, impl_cfg, frozenset(members))
                    )
                index = end + 1
                continue
        if tokens[index] == "mod":
            name, name_index = next_identifier(tokens, index + 1)
            brace, end = body_end(tokens, name_index + 1)
            if brace is None:
                if name in surface.declared_modules and (pending_path is not None or name in surface.source_paths):
                    raise InventoryError(f"{path}: ambiguous declared module {name!r}")
                old_gate = surface.gates.get(("mod", name), "")
                gate = pending_cfg
                if name in surface.declared_modules:
                    gate = alternative_cfg(old_gate, gate)
                surface.declared_modules.add(name)
                surface.gates[("mod", name)] = gate
                if pending_path is not None:
                    surface.source_paths[name] = pending_path
                    pending_path = None
            elif pending_path is not None:
                raise InventoryError(f"{path}: path attribute requires a file module")
            index = end + 1
            pending_cfg = ""
            continue
        if tokens[index] in {"enum", "fn", "mod", "struct", "trait", "union"}:
            # Skip private item bodies wholesale so a nested `pub` item (most
            # notably the sealed-trait pattern) is not mistaken for a public
            # child of the file module.
            _, end = body_end(tokens, index + 1)
            index = end + 1
            pending_cfg = ""
            continue
        if tokens[index] not in {"#", "[", "]"}:
            if pending_path is not None:
                raise InventoryError(f"{path}: path attribute requires a file module")
            pending_cfg = ""
        index += 1
    if pending_path is not None:
        raise InventoryError(f"{path}: dangling module path")
    for name, definition in surface.definitions.items():
        definition_gate = surface.gates.get(("definition", name), "")
        grouped: dict[tuple[str, str, bool], list[str]] = {}
        for kind, member, gate, from_impl in definition.members:
            effective = merge_cfg(definition_gate, gate) if from_impl else gate
            grouped.setdefault((kind, member, from_impl), []).append(effective)
        definition.members = {
            (kind, member, union_cfg(gates), from_impl)
            for (kind, member, from_impl), gates in grouped.items()
        }
    return surface


def rust_module_gates(surfaces: dict[str, ModuleSurface]) -> dict[str, str]:
    """Resolve each file module's effective gate from its declaration chain."""
    parents: dict[str, list[tuple[str, str]]] = {}
    for parent, surface in surfaces.items():
        for child in surface.declared_modules:
            parents.setdefault(child, []).append(
                (parent, surface.gates.get(("mod", child), ""))
            )
    resolved = {"lib": ""}
    visiting: set[str] = set()

    def resolve(module: str) -> str:
        if module in resolved:
            return resolved[module]
        if module in visiting:
            raise InventoryError(f"cyclic Rust module declarations involving {module!r}")
        visiting.add(module)
        candidates = parents.get(module, [])
        parent_names = {parent for parent, _ in candidates}
        if len(parent_names) != 1:
            if not candidates:
                raise InventoryError(f"Rust module {module!r} has no declaring parent")
            raise InventoryError(f"Rust module {module!r} has ambiguous declaring parents")
        parent = candidates[0][0]
        declaration_gate = union_cfg([gate for _, gate in candidates])
        gate = merge_cfg(resolve(parent), declaration_gate)
        visiting.remove(module)
        resolved[module] = gate
        return gate

    for module in surfaces:
        if module != "lib" and module in parents:
            resolve(module)
    return resolved


def resolve_module_origin(
    surfaces: dict[str, ModuleSurface], source_module: str, origin: str
) -> str:
    """Resolve bounded module paths through declared module identities."""
    parts = origin.split("::") if origin else []
    module = source_module
    if parts and parts[0] == "crate":
        module = "lib"
        parts.pop(0)
    elif parts and parts[0] == "self":
        parts.pop(0)
    while parts and parts[0] == "super":
        parents = [
            name for name, surface in surfaces.items()
            if module in surface.declared_modules
        ]
        if len(parents) != 1:
            raise InventoryError(f"unresolved Rust parent of {module!r}")
        module = parents[0]
        parts.pop(0)
    for part in parts:
        surface = surfaces.get(module)
        candidates = [] if surface is None else [
            child for child in surface.declared_modules
            if child.split("::")[-1] == part and child in surfaces
        ]
        if len(candidates) != 1:
            raise InventoryError(f"unresolved Rust module path {origin!r} from {source_module!r}")
        module = candidates[0]
    return module


def resolve_declaration(
    surfaces: dict[str, ModuleSurface],
    module: str,
    name: str,
    *,
    public_only: bool,
    seen: frozenset[tuple[str, str, bool]] = frozenset(),
) -> tuple[str, str, Definition, str]:
    """Resolve a local/imported spelling to its defining declaration."""
    key = (module, name, public_only)
    if key in seen:
        raise InventoryError(f"cyclic Rust name resolution for {module}::{name}")
    surface = surfaces.get(module)
    if surface is None:
        raise InventoryError(f"unknown source module {module!r} for {module}::{name}")
    definition = surface.definitions.get(name)
    bindings = surface.uses if public_only else surface.imports
    forwarded = [entry for entry in bindings if entry[2] == name]
    if definition is not None and forwarded:
        raise InventoryError(f"ambiguous Rust definition/import identity for {module}::{name}")
    if definition is not None:
        return (
            module,
            name,
            definition,
            surface.gates.get(("definition", name), ""),
        )
    if not forwarded:
        raise InventoryError(f"unresolved Rust identity for {module}::{name}")
    resolutions: list[tuple[str, str, Definition, str]] = []
    for origin, source, _, binding_gate in forwarded:
        target = resolve_declaration(
            surfaces,
            resolve_module_origin(surfaces, module, origin),
            source,
            public_only=public_only,
            seen=seen | {key},
        )
        resolutions.append((*target[:3], merge_cfg(binding_gate, target[3])))
    identities = {(entry[0], entry[1]) for entry in resolutions}
    if len(identities) != 1:
        raise InventoryError(f"ambiguous Rust import identity for {module}::{name}")
    target_module, target_name, target_definition, _ = resolutions[0]
    return (
        target_module,
        target_name,
        target_definition,
        union_cfg([entry[3] for entry in resolutions]),
    )


def resolve_type_path(
    surfaces: dict[str, ModuleSurface],
    module_gates: dict[str, str],
    source_module: str,
    path: tuple[str, ...],
    *,
    alias_seen: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[str, str, Definition, str] | None:
    """Resolve a nominal internal type path, following public type aliases."""
    if not path:
        raise InventoryError("empty Rust type identity")
    if path[0] in {"std", "core", "alloc"}:
        return None
    module = resolve_module_origin(surfaces, source_module, "::".join(path[:-1]))
    name = path[-1]
    target_module, target_name, definition, route_gate = resolve_declaration(
        surfaces, module, name, public_only=False
    )
    gate = merge_cfg(
        module_gates.get(target_module, ""),
        route_gate,
    )
    if definition.kind != "type" or not definition.alias_targets:
        return target_module, target_name, definition, gate
    alias_key = (target_module, target_name)
    if alias_key in alias_seen:
        raise InventoryError(
            f"cyclic public type alias while resolving {target_module}::{target_name}"
        )
    targets: list[tuple[str, str, Definition, str] | None] = []
    for alias_path, alias_gate in definition.alias_targets:
        target = resolve_type_path(
            surfaces,
            module_gates,
            target_module,
            alias_path,
            alias_seen=alias_seen | {alias_key},
        )
        if target is None:
            targets.append(None)
        else:
            targets.append((*target[:3], merge_cfg(alias_gate, target[3])))
    if all(target is None for target in targets):
        return None
    if any(target is None for target in targets):
        raise InventoryError(f"ambiguous external/internal alias {target_module}::{target_name}")
    internal = [target for target in targets if target is not None]
    identities = {(target[0], target[1]) for target in internal}
    if len(identities) != 1:
        raise InventoryError(f"conflicting public type alias {target_module}::{target_name}")
    concrete_module, concrete_name, concrete_definition, _ = internal[0]
    return (
        concrete_module,
        concrete_name,
        concrete_definition,
        merge_cfg(gate, union_cfg([target[3] for target in internal])),
    )


def attach_inherent_impls(
    surfaces: dict[str, ModuleSurface], module_gates: dict[str, str]
) -> None:
    """Attach every public inherent member to its one nominal definition."""
    for source_module, surface in surfaces.items():
        for impl in surface.impls:
            if not impl.members:
                continue
            try:
                target = resolve_type_path(
                    surfaces, module_gates, source_module, impl.target
                )
            except InventoryError as error:
                raise InventoryError(
                    f"cannot resolve public inherent impl in {source_module}: {error}"
                ) from error
            if target is None:
                raise InventoryError(
                    f"public inherent impl in {source_module} targets an external alias"
                )
            target_module, target_name, definition, target_gate = target
            for kind, member, member_gate, _ in impl.members:
                definition.members.add(
                    (
                        kind,
                        member,
                        merge_cfg(
                            target_gate,
                            module_gates.get(source_module, ""),
                            impl.gate,
                            member_gate,
                        ),
                        True,
                    )
                )
    for surface in surfaces.values():
        for definition in surface.definitions.values():
            grouped: dict[tuple[str, str, bool], list[str]] = {}
            for kind, member, gate, from_impl in definition.members:
                grouped.setdefault((kind, member, from_impl), []).append(gate)
            definition.members = {
                (kind, member, union_cfg(gates), from_impl)
                for (kind, member, from_impl), gates in grouped.items()
            }


def declared_path_modules(
    repo: Path, module_paths: dict[str, Path], surfaces: dict[str, ModuleSurface]
) -> set[str]:
    """Load literal path roots and their file modules inside the packaged crate."""
    root = repo.resolve()
    loaded: set[str] = set()
    claimed = {path.resolve() for path in module_paths.values()}

    def checked(path: Path) -> Path:
        resolved = checked_rust_source(path if path.is_absolute() else root / path, root)
        if resolved.suffix != ".rs":
            raise InventoryError(f"unsupported Rust module path: {path}")
        return resolved

    def load(parent: str, child: str, literal: str | None) -> None:
        parent_path = module_paths[parent]
        base = rust_module_directory(parent_path)
        implicit = [base / f"{child}.rs", base / child / "mod.rs"]
        if literal is not None:
            if Path(literal).is_absolute():
                raise InventoryError(f"absolute Rust module path: {literal}")
            candidate = checked(parent_path.parent / literal)
            if any(path.exists() and path.resolve() != candidate for path in implicit):
                raise InventoryError(f"ambiguous explicit Rust module {child!r}")
        else:
            existing = [path for path in implicit if path.exists()]
            if len(existing) != 1:
                raise InventoryError(f"missing or ambiguous Rust module {child!r} under {parent_path}")
            candidate = checked(existing[0])
        if candidate in claimed:
            raise InventoryError(f"cyclic or duplicate Rust module path: {candidate}")
        claimed.add(candidate)
        key = child if parent == "lib" else f"{parent}::{child}"
        if key in surfaces:
            raise InventoryError(f"ambiguous Rust module identity: {key}")
        module_paths[key] = candidate
        surface = inspect_rust_module(candidate, root)
        surfaces[key] = surface
        loaded.add(key)
        for name in sorted(surface.declared_modules):
            load(key, name, surface.source_paths.get(name))

    for parent in list(surfaces):
        for child, literal in surfaces[parent].source_paths.items():
            load(parent, child, literal)

    for key in loaded:
        surface = surfaces[key]
        children = {name: f"{key}::{name}" for name in surface.declared_modules}
        surface.public_modules = {children[name] for name in surface.public_modules}
        surface.declared_modules = set(children.values())
        for name, qualified in children.items():
            surface.gates[("mod", qualified)] = surface.gates[("mod", name)]
    return loaded


def rust_inventory(repo: Path) -> list[str]:
    src = repo / "src"
    lib_path = src / "lib.rs"
    if not lib_path.is_file():
        raise InventoryError(f"missing Rust crate root: {lib_path}")
    # The C ABI implementation is a private Rust module and has its own
    # complete header/Rust/ELF inventory. Excluding that subtree avoids
    # treating ordinary nested leaf names (for example
    # `ffi::codecs::device_read`) as crate-root Rust API module identities.
    source_paths = sorted(
        path
        for path in src.rglob("*.rs")
        if path.relative_to(src).parts[0] != "ffi"
        and not (
            path.relative_to(src).parts[0] == "cuda" and path.name != "mod.rs"
        )
    )
    included_paths: set[Path] = set()
    for path in source_paths:
        included_paths.update(rust_included_sources(path, repo))
    module_paths: dict[str, Path] = {}
    for path in source_paths:
        if path.resolve() in included_paths:
            continue
        # Rust permits a module to live in either `name.rs` or
        # `name/mod.rs`. Treat both as the same logical module so mechanical
        # source decomposition cannot create a false public-API change.
        name = path.parent.name if path.name == "mod.rs" else path.stem
        if name in module_paths:
            raise InventoryError(
                f"ambiguous Rust module stem {name!r}: {module_paths[name]} and {path}"
            )
        module_paths[name] = path
    surfaces = {name: inspect_rust_module(path, repo) for name, path in module_paths.items()}
    path_modules = declared_path_modules(repo, module_paths, surfaces)
    module_gates = rust_module_gates(surfaces)
    attach_inherent_impls(surfaces, module_gates)
    root = surfaces["lib"]
    reachable: list[tuple[str, str, str, str, bool]] = []
    lines: set[str] = set()
    pending_modules = list(root.public_modules)
    while pending_modules:
        module = pending_modules.pop()
        module_gate = module_gates.get(module, "")
        lines.add(f"module cugeo_raster::{module}{cfg_suffix(module_gate)}")
        module_surface = surfaces.get(module)
        if module_surface is None:
            raise InventoryError(f"public module cugeo_raster::{module} has no unambiguous source file")
        if module_surface.public_modules:
            if module not in path_modules:
                raise InventoryError(f"nested public modules in cugeo_raster::{module} are unsupported")
            pending_modules.extend(module_surface.public_modules)
        for definition in module_surface.definitions.values():
            if not definition.declared_public or definition.kind == "mod":
                continue
            gate = merge_cfg(module_gate, module_surface.gates.get(("definition", definition.name), ""))
            reachable.append((module, definition.name, f"cugeo_raster::{module}::{definition.name}", gate, False))
        # A private child of a public module is a source file of that module,
        # so an item it holds and the parent re-exports is the parent's own
        # item: its only public path is the parent's.
        private_children = module_surface.declared_modules - module_surface.public_modules
        for origin, source_name, exported, use_gate in module_surface.uses:
            origin = resolve_module_origin(surfaces, module, origin)
            gate = merge_cfg(module_gate, use_gate)
            reachable.append(
                (
                    origin,
                    source_name,
                    f"cugeo_raster::{module}::{exported}",
                    gate,
                    origin not in private_children,
                )
            )
    for definition in root.definitions.values():
        if definition.declared_public and definition.name not in root.public_modules:
            gate = root.gates.get(("definition", definition.name), "")
            reachable.append(("lib", definition.name, f"cugeo_raster::{definition.name}", gate, False))
    for origin, source_name, exported, use_gate in root.uses:
        origin = resolve_module_origin(surfaces, "lib", origin)
        reachable.append((origin, source_name, f"cugeo_raster::{exported}", use_gate, True))
    grouped_reachable: dict[str, list[tuple[str, str, str, str, bool]]] = {}
    for entry in reachable:
        grouped_reachable.setdefault(entry[2], []).append(entry)
    reachable = []
    for public_path, entries in grouped_reachable.items():
        identities = {(origin, name, is_reexport) for origin, name, _, _, is_reexport in entries}
        if len(identities) != 1:
            raise InventoryError(f"conflicting public paths for {public_path}")
        origin, name, _, _, is_reexport = entries[0]
        reachable.append((origin, name, public_path, union_cfg([entry[3] for entry in entries]), is_reexport))
    for origin, name, public_path, gate, is_reexport in reachable:
        current_origin, current_name, definition, definition_gate = resolve_declaration(
            surfaces, origin, name, public_only=True
        )
        effective_item_gate = merge_cfg(
            gate, module_gates.get(current_origin, ""), definition_gate
        )
        nominal = resolve_type_path(
            surfaces, module_gates, current_origin, (current_name,)
        )
        member_definition = definition
        member_identity_gate = effective_item_gate
        if nominal is not None:
            _, _, member_definition, nominal_gate = nominal
            member_identity_gate = merge_cfg(effective_item_gate, nominal_gate)
            effective_item_gate = member_identity_gate
        if is_reexport:
            lines.add(f"reexport {public_path}{cfg_suffix(effective_item_gate)}")
        else:
            lines.add(f"{definition.kind} {public_path}{cfg_suffix(effective_item_gate)}")
        for kind, member, member_gate, from_impl in member_definition.members:
            if definition is not member_definition and not from_impl:
                continue
            effective_gate = merge_cfg(member_identity_gate, member_gate)
            lines.add(f"{kind} {public_path}::{member}{cfg_suffix(effective_gate)}")
    return sorted(lines)


def target_mentions(target: ast.AST, name: str) -> bool:
    return any(isinstance(node, ast.Name) and node.id == name for node in ast.walk(target))


COMPOUND_STATEMENTS = tuple(
    statement
    for statement in (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.Try,
        getattr(ast, "TryStar", None),
        ast.With,
        ast.AsyncWith,
        getattr(ast, "Match", None),
    )
    if statement is not None
)


def nested_binding_names(statement: ast.stmt) -> set[str]:
    """Return names a module-level compound statement might bind or delete.

    Function and class bodies have their own scopes. Their declaration names
    can be conditional module bindings, but names inside those bodies cannot
    shadow an exported module binding and must not produce false positives for
    a module-level function and a class method with the same name.
    """

    class BindingVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.names: set[str] = set()

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                self.names.add(node.id)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.names.add(node.name)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.names.add(node.name)

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.names.add(node.name)

        def visit_Import(self, node: ast.Import) -> None:
            self.names.update(
                alias.asname or alias.name.split(".", 1)[0]
                for alias in node.names
                if alias.name != "*"
            )

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            self.names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name != "*"
            )

        def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
            if node.name:
                self.names.add(node.name)
            for child in node.body:
                self.visit(child)

        def visit_MatchAs(self, node: ast.MatchAs) -> None:
            if node.name:
                self.names.add(node.name)
            self.generic_visit(node)

        def visit_MatchStar(self, node: ast.MatchStar) -> None:
            if node.name:
                self.names.add(node.name)

    visitor = BindingVisitor()
    visitor.visit(statement)
    return visitor.names


def reject_conditional_export_bindings(
    tree: ast.Module, path: Path, exported: set[str]
) -> None:
    watched = exported | {"__all__", "__version__"}
    for statement in tree.body:
        if not isinstance(statement, COMPOUND_STATEMENTS):
            continue
        affected = sorted(watched.intersection(nested_binding_names(statement)))
        if affected:
            raise InventoryError(
                f"{path}: compound statement may bind or delete public names: {affected}"
            )


def literal_assignment(tree: ast.Module, path: Path, name: str) -> ast.Assign:
    assignments = [
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == name
    ]
    if len(assignments) != 1:
        raise InventoryError(f"{path}: expected exactly one simple top-level {name} assignment")
    allowed = assignments[0]
    for node in ast.walk(tree):
        if node is allowed:
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(target_mentions(target, name) for target in targets):
                raise InventoryError(f"{path}: later or complex mutation of {name} is unsupported")
        if isinstance(node, ast.Delete) and any(target_mentions(target, name) for target in node.targets):
            raise InventoryError(f"{path}: deletion of {name} is unsupported")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == name
        ):
            raise InventoryError(f"{path}: method mutation of {name} is unsupported")
    return allowed


def literal_all(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assignment = literal_assignment(tree, path, "__all__")
    value = ast.literal_eval(assignment.value)
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        raise ValueError(f"{path}: __all__ must be a literal list of strings")
    if len(value) != len(set(value)):
        raise ValueError(f"{path}: __all__ contains duplicate names")
    reject_conditional_export_bindings(tree, path, set(value))
    bound: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            bound.add(node.name)
        elif isinstance(node, ast.ImportFrom):
            bound.update(alias.asname or alias.name for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.Import):
            bound.update(alias.asname or alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            bound.update(target.id for target in targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    raise InventoryError(f"{path}: complex top-level deletion is unsupported")
                bound.discard(target.id)
    missing = sorted(set(value) - bound)
    if missing:
        raise ValueError(f"{path}: __all__ contains unbound names: {missing}")
    return value


def python_inventory(repo: Path) -> list[str]:
    package = repo / "cugeo" / "raster"
    init_path = package / "__init__.py"
    if not init_path.is_file():
        raise InventoryError(f"missing Python package root: {init_path}")
    modules: list[Path] = []
    sources = python_modules(repo)
    for path in sorted(sources.values()):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if any(isinstance(node, ast.Name) and node.id == "__all__" for node in ast.walk(tree)):
            modules.append(path)
    if init_path not in modules:
        raise ValueError("cugeo.raster package root must define __all__")
    lines: list[str] = []
    for path in modules:
        module = next(name for name, source in sources.items() if source == path)
        for name in literal_all(path):
            lines.append(f"export {module}.{name}")
    # __version__ is intentionally public but is not included in __all__.
    init_tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    version_assignment = literal_assignment(init_tree, init_path, "__version__")
    try:
        version = ast.literal_eval(version_assignment.value)
    except (ValueError, TypeError) as error:
        raise InventoryError(f"{init_path}: __version__ must be one literal string") from error
    if not isinstance(version, str) or not version:
        raise InventoryError(f"{init_path}: __version__ must be one non-empty literal string")
    lines.append("attribute cugeo.raster.__version__")
    return sorted(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("language", choices=("rust", "python"))
    parser.add_argument("repo", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    try:
        inventory = rust_inventory(args.repo) if args.language == "rust" else python_inventory(args.repo)
    except (InventoryError, OSError, SyntaxError, ValueError) as error:
        print(f"public API inventory error: {error}", file=sys.stderr)
        return 2
    print("\n".join(inventory))
    return 0


if __name__ == "__main__":
    sys.exit(main())
