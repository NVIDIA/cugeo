# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The header parse of tools/abi_mirrors.py: one header set's declarations as an `abi_model.Api`.

`Parser(clang, root, spec).parse()` parses the set's entry headers as C11 with its include
directories, relative to `root`, and returns the declarations of its owned files in declaration
order, the macro constants, evaluated by a second parse, before the enumerators. A parameter of
array or function type is the pointer C adjusts it to. The parse adds BINDGEN_EXTRA_CLANG_ARGS when
set, else the gcc include directory when libclang has no resource headers; `cuda.h` comes from
CUDA_HOME, CUDA_PATH or /usr/local/cuda, else from a temporary header declaring the set's
`cuda_handles`. It raises `abi_model.GenerationError` on a construct the generator does not mirror
exactly (its own checks and those of `abi_checks.ModelChecks`), a constant declared twice, an
enumerator outside its carrier's range and an entry point the set names that the headers do not
declare.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

from abi_checks import ModelChecks
from abi_libclang import (BUILTINS, CALLING_CONVENTION_C, ENUM_CONSTANT, ENUM_DECL, EVAL_INT, FIELD_DECL, FIRST_ATTR,
                          FIRST_EXPR, FIRST_REF, FUNCTION_DECL, INCLUSION_DIRECTIVE, LAST_ATTR, LAST_EXPR, LAST_REF,
                          LINKAGE_EXTERNAL, MACRO_DEFINITION, MACRO_EXPANSION, PARM_DECL, STRUCT_DECL,
                          T_CONSTANT_ARRAY, T_ELABORATED, T_FUNCTION_NO_PROTO, T_FUNCTION_PROTO,
                          T_INCOMPLETE_ARRAY, T_POINTER, T_RECORD, T_TYPEDEF, T_VOID, TYPEDEF_DECL, UNEXPOSED_ATTR,
                          UNION_DECL, VAR_DECL, VISIBILITY_ATTR, VISIBILITY_DEFAULT, WARN_UNUSED_RESULT_ATTR, Clang,
                          Cursor, Type)
from abi_model import (FIXED_WIDTH, INTEGER_RANGES, LP64, VOID, Api, Array, Constant, Field, FnProto, FnTypedef,
                       GenerationError, HeaderSet, Opaque, Pointer, Prim, Record, Struct)


TOP_LEVEL = frozenset({TYPEDEF_DECL, STRUCT_DECL, UNION_DECL, ENUM_DECL, FUNCTION_DECL, VAR_DECL,
                       MACRO_DEFINITION, MACRO_EXPANSION, INCLUSION_DIRECTIVE})
ENTRY_POINT_ATTRIBUTES = frozenset({"visibility", "nonnull", "warn_unused_result", "deprecated"})


def needs_host_cc(library: Path) -> bool:
    """Whether the parse runs `cc` to find the compiler's include directory: BINDGEN_EXTRA_CLANG_ARGS is
    unset and the directory of `library` holds no libclang resource headers."""
    if os.environ.get("BINDGEN_EXTRA_CLANG_ARGS") is not None:
        return False
    return not any(Path(os.path.realpath(library)).parent.glob("clang/*/include/stddef.h"))


def _resource_arguments(clang: Clang) -> list[str]:
    extra = os.environ.get("BINDGEN_EXTRA_CLANG_ARGS")
    if extra is not None:
        return shlex.split(extra)
    if not needs_host_cc(clang.path):
        return []
    try:
        gcc = subprocess.run(["cc", "-print-file-name=include"], check=True, capture_output=True,
                             text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise GenerationError("libclang has no resource headers and cc is unavailable") from error
    return ["-isystem", gcc]


def cuda_include() -> Path:
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(variable):
            return Path(os.environ[variable]) / "include"
    return Path("/usr/local/cuda/include")


class Parser(ModelChecks):
    """One header set's parse: the declarations of its owned files."""

    def __init__(self, clang: Clang, root: Path, spec: "HeaderSet", extra_includes: tuple[Path, ...] = ()) -> None:
        self.clang = clang
        self.root = root
        self.spec = spec
        self.extra_includes = extra_includes
        self.owned = [os.path.realpath(root / path) for path in spec.owned]
        self.api = Api()
        self.records: dict[str, str] = {}
        self.opaque_records: dict[str, str] = {}
        self.callback_names: set[str] = set()
        self.groups = 0
        self.swept: set[str] = set()
        self.unit = None
        self.stub: tempfile.TemporaryDirectory | None = None

    def owns(self, path: str) -> bool:
        return any(path == owned or path.startswith(owned + os.sep) for owned in self.owned)

    def arguments(self) -> list[str]:
        arguments = ["-x", "c", "-std=c11"]
        for directory in self.extra_includes:
            arguments += ["-I", str(directory)]
        for directory in self.spec.include_dirs:
            arguments += ["-I", str(self.root / directory)]
        if self.spec.cuda_handles:
            cuda = cuda_include()
            if not (cuda / "cuda.h").is_file():
                if self.stub is None:
                    self.stub = tempfile.TemporaryDirectory(prefix="abi-mirrors-cuda-")
                    Path(self.stub.name, "cuda.h").write_text(self.spec.cuda_handles, encoding="utf-8")
                cuda = Path(self.stub.name)
            arguments += ["-isystem", str(cuda)]
        return arguments + _resource_arguments(self.clang)

    def parse(self) -> Api:
        source = "".join(f'#include "{header}"\n' for header in self.spec.entry)
        source += "".join(f"typedef {ctype} abi_mirrors_model_{position};\n" for position, ctype in enumerate(LP64))
        index, unit = self.clang.parse(source, self.arguments())
        self.unit = unit
        try:
            children = self.clang.children(self.clang.getTranslationUnitCursor(unit))
            self.check_model(children)
            top = [cursor for cursor in children if self.owns(self.clang.file_of(cursor))]
            for cursor in top:
                if cursor.kind not in TOP_LEVEL:
                    raise GenerationError(f"{self.clang.spelling(cursor) or 'a declaration'}: cursor kind "
                                          f"{cursor.kind} is not mirrored")
                self.refuse_qualifiers(cursor, "")
            for cursor in sorted(top, key=lambda cursor: cursor.kind != TYPEDEF_DECL):
                self.register(cursor)
            macros = []
            previous = None
            for cursor in top:
                if cursor.kind == MACRO_DEFINITION:
                    name = self.clang.spelling(cursor)
                    if self.macro_candidate(unit, cursor, name):
                        macros.append(name)
                elif cursor.kind not in (MACRO_EXPANSION, INCLUSION_DIRECTIVE):
                    self.declare(unit, cursor, previous)
                    previous = cursor
        finally:
            self.clang.disposeTranslationUnit(unit)
            self.clang.disposeIndex(index)
        names = macros + [constant.name for constant in self.api.constants]
        duplicate = sorted({name for name in names if names.count(name) > 1})
        if duplicate:
            raise GenerationError(f"constants declared twice: {duplicate}")
        self.api.constants = self.evaluate(macros) + self.api.constants
        if self.stub is not None:
            self.stub.cleanup()
        missing = sorted(set(self.spec.functions) - set(self.api.functions))
        if missing:
            raise GenerationError(f"functions not declared: {missing}")
        self.check_layouts()
        return self.api

    def key(self, ctype: Type) -> str:
        spelled = self.clang.text(self.clang.getTypeSpelling(self.clang.getCanonicalType(ctype)))
        return re.sub(r"^(?:const\s+)+", "", spelled)

    def register(self, cursor: Cursor) -> None:
        clang = self.clang
        if cursor.kind == TYPEDEF_DECL:
            name = clang.spelling(cursor)
            if clang.attributes(cursor):
                raise GenerationError(f"{name}: attribute cursor kinds {clang.attributes(cursor)} on a typedef are "
                                      "not mirrored")
            underlying = clang.getTypedefDeclUnderlyingType(cursor)
            canonical = clang.getCanonicalType(underlying)
            if canonical.kind == T_RECORD:
                key = self.key(underlying)
                if clang.Type_getSizeOf(canonical) >= 0:
                    self.records.setdefault(key, name)
                else:
                    self.opaque_records.setdefault(key, name)
            elif canonical.kind == T_POINTER and clang.getCanonicalType(
                    clang.getPointeeType(canonical)).kind == T_FUNCTION_PROTO:
                self.callback_names.add(name)
        elif cursor.kind == UNION_DECL:
            raise GenerationError(f"union {clang.spelling(cursor)}: unions are not mirrored, nor typedefs of them")
        elif cursor.kind == STRUCT_DECL:
            name = clang.spelling(cursor)
            if not name or "unnamed" in name or clang.Cursor_isAnonymous(cursor):
                return
            key = self.key(clang.getCursorType(cursor))
            if clang.isCursorDefinition(cursor):
                self.records.setdefault(key, f"struct {name}")
            else:
                self.opaque_records.setdefault(key, f"struct {name}")

    def declare(self, unit, cursor: Cursor, previous: Cursor | None) -> None:
        clang = self.clang
        if cursor.kind == TYPEDEF_DECL:
            name = clang.spelling(cursor)
            underlying = clang.getTypedefDeclUnderlyingType(cursor)
            key = self.key(underlying)
            if self.records.get(key) == name:
                self.add_struct(unit, name, name, clang.getTypeDeclaration(clang.getCanonicalType(underlying)))
            elif self.opaque_records.get(key) == name:
                self.api.opaques.append(name)
            elif name in self.callback_names:
                pointee = clang.getPointeeType(underlying)
                if pointee.kind != T_FUNCTION_PROTO:
                    pointee = clang.getPointeeType(clang.getCanonicalType(underlying))
                names = [clang.spelling(child) for child in clang.children(cursor) if child.kind == PARM_DECL]
                self.api.callbacks[name] = self.proto(pointee, names)
        elif cursor.kind == STRUCT_DECL:
            name = clang.spelling(cursor)
            if not name or "unnamed" in name or clang.Cursor_isAnonymous(cursor):
                return
            key = self.key(clang.getCursorType(cursor))
            spelled = f"struct {name}"
            if clang.isCursorDefinition(cursor) and self.records.get(key) == spelled:
                self.add_struct(unit, spelled, spelled, cursor)
            elif not clang.isCursorDefinition(cursor) and self.opaque_records.get(key) == spelled:
                if spelled not in self.api.opaques:
                    self.api.opaques.append(spelled)
        elif cursor.kind == ENUM_DECL:
            self.groups += 1
            group = self.groups
            integer = clang.getCanonicalType(clang.getEnumDeclIntegerType(cursor))
            if clang.Type_getSizeOf(integer) > 8:
                raise GenerationError(f"enum {clang.spelling(cursor)}: enumerators wider than 64 bits are not mirrored")
            carrier = self.carrier(cursor, previous)
            self.api.enumerations[group] = clang.spelling(previous)
            for child in clang.children(cursor):
                if child.kind == ENUM_CONSTANT:
                    name = clang.spelling(child)
                    if self.widest(child) > 8:
                        raise GenerationError(f"{name}: an initializer wider than 64 bits, which the "
                                              "enumerator's type truncates, is not mirrored")
                    rust = self.integer(clang.getEnumDeclIntegerType(cursor), name)
                    value = (clang.getEnumConstantDeclValue(child) if rust.startswith("i")
                             else clang.getEnumConstantDeclUnsignedValue(child))
                    low, high = INTEGER_RANGES[carrier]
                    if not low <= value <= high:
                        raise GenerationError(f"{name} = {value} does not fit {carrier}, the type of its carrier")
                    self.api.constants.append(Constant(name, value, carrier, group))
        elif cursor.kind == FUNCTION_DECL:
            name = clang.spelling(cursor)
            if name not in self.spec.functions:
                return
            function = clang.getCursorType(cursor)
            if function.kind != T_FUNCTION_PROTO:
                raise GenerationError(f"{name}: a function declaration needs a prototype")
            written = [self.attribute_name(unit, child) for child in clang.children(cursor)
                       if FIRST_ATTR <= child.kind <= LAST_ATTR]
            refused = [attribute for attribute in written if attribute not in ENTRY_POINT_ATTRIBUTES]
            if refused:
                raise GenerationError(f"{name}: attributes {refused} on an entry point are not mirrored; those that "
                                      f"leave the ABI alone are {sorted(ENTRY_POINT_ATTRIBUTES)}")
            if clang.getCursorVisibility(cursor) != VISIBILITY_DEFAULT:
                raise GenerationError(f"{name}: an entry point without default visibility is not mirrored")
            if clang.getCursorLinkage(cursor) != LINKAGE_EXTERNAL:
                raise GenerationError(f"{name}: an entry point without external linkage is not mirrored")
            names = [clang.spelling(clang.Cursor_getArgument(cursor, position))
                     for position in range(clang.Cursor_getNumArguments(cursor))]
            self.api.functions[name] = self.proto(function, names)
        elif cursor.kind == VAR_DECL:
            raise GenerationError(f"{clang.spelling(cursor)}: variables are not mirrored")

    def attribute_name(self, unit, attribute: Cursor) -> str:
        """The name of an attribute: by cursor kind where libclang exposes it, else by its first token where it
        is written (`__name__` read as `name`); an unexposed attribute spelled through a macro has no token and
        is named by its cursor kind."""
        if attribute.kind == VISIBILITY_ATTR:
            return "visibility"
        if attribute.kind == WARN_UNUSED_RESULT_ATTR:
            return "warn_unused_result"
        if attribute.kind == UNEXPOSED_ATTR:
            tokens = self.clang.tokens(unit, attribute)
            if tokens:
                return re.sub(r"^__(\w+)__$", r"\1", tokens[0])
        return f"cursor kind {attribute.kind}"

    def add_struct(self, unit, c_name: str, spelling: str, record: Cursor, anonymous: bool = False) -> None:
        clang = self.clang
        record_type = clang.getCursorType(record)
        fields = []
        for child in clang.children(record):
            if child.kind in (STRUCT_DECL, UNION_DECL):
                if clang.Cursor_isAnonymousRecordDecl(child):
                    raise GenerationError(f"{c_name}: anonymous struct and union members are not mirrored")
                continue
            if child.kind != FIELD_DECL:
                raise GenerationError(f"{c_name}: cursor kind {child.kind} in a struct is not mirrored")
            name = clang.spelling(child)
            if clang.Cursor_isBitField(child):
                raise GenerationError(f"{c_name}.{name}: bitfields are not mirrored")
            for part in clang.children(child):
                if not (FIRST_REF <= part.kind <= LAST_REF or FIRST_EXPR <= part.kind <= LAST_EXPR
                        or part.kind in (PARM_DECL, STRUCT_DECL, UNION_DECL)):
                    raise GenerationError(f"{c_name}.{name}: cursor kind {part.kind} (an attribute or other "
                                          "declaration on a field) is not mirrored")
            field_type = clang.getCursorType(child)
            canonical = clang.getCanonicalType(field_type)
            if canonical.kind == T_RECORD and self.key(field_type) not in self.records:
                inner = clang.getTypeDeclaration(canonical)
                spelled = clang.spelling(inner)
                if inner.kind != STRUCT_DECL or not (clang.Cursor_isAnonymous(inner) or "unnamed" in spelled):
                    raise GenerationError(f"{c_name}.{name}: unions and foreign aggregates are not mirrored")
                nested = f"{c_name}.{name}"
                self.add_struct(unit, nested, nested, inner, anonymous=True)
                ctype = Record(nested)
            else:
                ctype = self.resolve(field_type, self.length_names(unit, child))
            fields.append(Field(name, ctype, clang.Cursor_getOffsetOfField(child) // 8,
                                clang.Type_getSizeOf(field_type)))
        laid_out = clang.fields(record_type)
        assert laid_out == [member.name for member in fields], f"{c_name}: the compiler lays out {laid_out}"
        struct = Struct(c_name, spelling, clang.Type_getSizeOf(record_type), clang.Type_getAlignOf(record_type),
                        fields)
        if anonymous:
            self.api.anonymous[c_name] = struct
        else:
            self.api.structs.append(struct)

    def length_names(self, unit, cursor: Cursor) -> list[str | None]:
        tokens = self.clang.tokens(unit, cursor)
        names = []
        for position, token in enumerate(tokens):
            if token == "[":
                closing = tokens.index("]", position)
                inside = tokens[position + 1:closing]
                names.append(inside[0] if len(inside) == 1 and re.fullmatch(r"[A-Za-z_]\w*", inside[0]) else None)
        return names

    def proto(self, function: Type, names: list[str]) -> FnProto:
        clang = self.clang
        canonical = clang.getCanonicalType(function)
        spelled = clang.text(clang.getTypeSpelling(canonical))
        if clang.isFunctionTypeVariadic(function):
            raise GenerationError("variadic functions are not mirrored")
        convention = clang.getFunctionTypeCallingConv(canonical)
        if convention != CALLING_CONVENTION_C:
            raise GenerationError(f"{spelled}: calling convention {convention} is not the C convention extern \"C\" "
                                  "mirrors")
        if "__attribute__" in spelled:
            raise GenerationError(f"{spelled}: attributes of a function type are not mirrored")
        count = clang.getNumArgTypes(function)
        params = tuple(self.parameter(clang.getArgType(function, position)) for position in range(count))
        if len(names) != count or not all(names):
            names = [""] * count
        return FnProto(self.resolve(clang.getResultType(function)), params, tuple(names))

    def parameter(self, ctype: Type):
        """A parameter's type after C adjusts it: an array is a pointer to its element and a function a pointer
        to it."""
        clang = self.clang
        canonical = clang.getCanonicalType(ctype)
        if canonical.kind in (T_CONSTANT_ARRAY, T_INCOMPLETE_ARRAY):
            while ctype.kind == T_ELABORATED:
                ctype = clang.Type_getNamedType(ctype)
            element = clang.getArrayElementType(ctype if ctype.kind == canonical.kind else canonical)
            return Pointer(self.resolve(element), bool(clang.isConstQualifiedType(element)))
        if canonical.kind == T_FUNCTION_NO_PROTO:
            raise GenerationError("function pointers need a prototype")
        if canonical.kind == T_FUNCTION_PROTO:
            return self.proto(ctype if ctype.kind == T_FUNCTION_PROTO else canonical, [])
        return self.resolve(ctype)

    def resolve(self, ctype: Type, length_names: list[str | None] | None = None):
        clang = self.clang
        kind = ctype.kind
        if kind == T_ELABORATED:
            return self.resolve(clang.Type_getNamedType(ctype), length_names)
        if kind == T_TYPEDEF:
            name = clang.text(clang.getTypedefName(ctype))
            if name in FIXED_WIDTH:
                return Prim(FIXED_WIDTH[name])
            if name in self.callback_names:
                return FnTypedef(name)
            key = self.key(ctype)
            if self.records.get(key) == name:
                return Record(name)
            if self.opaque_records.get(key) == name:
                return Opaque(name)
            declaration = clang.getTypeDeclaration(ctype)
            if clang.attributes(declaration):
                raise GenerationError(f"{name}: attribute cursor kinds {clang.attributes(declaration)} on a typedef "
                                      "are not mirrored")
            underlying = clang.getTypedefDeclUnderlyingType(declaration)
            if os.path.basename(clang.file_of(declaration)) == "cuda.h":
                self.api.cuda_typedefs[name] = self.key(ctype)
            return self.resolve(underlying, length_names)
        if kind == T_RECORD:
            key = self.key(ctype)
            if key in self.records:
                return Record(self.records[key])
            if clang.Type_getSizeOf(ctype) < 0:
                return Opaque(self.opaque_records.get(key, key))
            raise GenerationError(f"{key}: a complete struct outside the header set is not mirrored")
        if kind == T_POINTER:
            pointee = clang.getPointeeType(ctype)
            canonical = clang.getCanonicalType(pointee)
            if canonical.kind == T_FUNCTION_PROTO:
                return self.proto(pointee if pointee.kind == T_FUNCTION_PROTO else canonical, [])
            if canonical.kind == T_FUNCTION_NO_PROTO:
                raise GenerationError("function pointers need a prototype")
            return Pointer(self.resolve(pointee), bool(clang.isConstQualifiedType(pointee)))
        if kind == T_CONSTANT_ARRAY:
            names = list(length_names or [])
            name = names.pop(0) if names else None
            return Array(self.resolve(clang.getArrayElementType(ctype), names),
                         clang.getArraySize(ctype), name)
        if kind == T_VOID:
            return VOID
        if kind in BUILTINS:
            return Prim(BUILTINS[kind])
        raise GenerationError(f"type {clang.text(clang.getTypeSpelling(ctype))} is not mirrored")

    def macro_candidate(self, unit, cursor: Cursor, name: str) -> bool:
        if self.clang.Cursor_isMacroBuiltin(cursor) or self.clang.Cursor_isMacroFunctionLike(cursor):
            return False
        if name in self.spec.skip_macros:
            return False
        return len(self.clang.tokens(unit, cursor)) > 1

    def evaluate(self, macros: list[str]) -> list[Constant]:
        if not macros:
            return []
        source = "".join(f'#include "{header}"\n' for header in self.spec.entry)
        source += "".join(f"static const __typeof__(({name})) abi_mirrors_{name} = ({name});\n"
                          for name in macros)
        index, unit = self.clang.parse(source, self.arguments())
        values: dict[str, Constant] = {}
        try:
            for cursor in self.clang.children(self.clang.getTranslationUnitCursor(unit)):
                spelled = self.clang.spelling(cursor)
                if cursor.kind != VAR_DECL or not spelled.startswith("abi_mirrors_"):
                    continue
                name = spelled.removeprefix("abi_mirrors_")
                width = self.clang.Type_getSizeOf(self.clang.getCanonicalType(self.clang.getCursorType(cursor)))
                if width > 8:
                    raise GenerationError(f"macro {name} has a {width}-byte type; integers wider than 64 bits are not "
                                          "mirrored")
                result = self.clang.Cursor_Evaluate(cursor)
                try:
                    if not result or self.clang.EvalResult_getKind(result) != EVAL_INT:
                        raise GenerationError(
                            f"macro {name} is not an integer constant; name it in skip_macros if it is no ABI value")
                    initializer = [child for child in self.clang.children(cursor)
                                   if FIRST_EXPR <= child.kind <= LAST_EXPR]
                    rust = self.integer(self.clang.getCursorType(initializer[-1]), f"macro {name}")
                    value = (self.clang.EvalResult_getAsLongLong(result) if rust.startswith("i")
                             else self.clang.EvalResult_getAsUnsigned(result))
                finally:
                    if result:
                        self.clang.EvalResult_dispose(result)
                values[name] = Constant(name, value, rust, None)
        finally:
            self.clang.disposeTranslationUnit(unit)
            self.clang.disposeIndex(index)
        assert sorted(values) == sorted(macros), f"macros not evaluated: {sorted(set(macros) - set(values))}"
        return [values[name] for name in macros]
