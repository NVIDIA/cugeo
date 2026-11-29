# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The refusals of tools/abi_mirrors.py's header parse, and the Rust typing of its constants.

`ModelChecks` is the base of `abi_parser.Parser` and reads the parser's `clang`, `root`, `unit`,
`api` and `swept`. Each check raises `abi_model.GenerationError`: a parse target that is not LP64,
with the sizes it found (`check_model`); naming the declaration, a struct whose compiler layout is
not the `#[repr(C)]` layout of its modelled fields, as alignment and packing attributes make it
(`check_layouts`); `volatile` or `_Atomic` in a declared type, a parameter's tokens or any typedef
those types name (`refuse_qualifiers`, `refuse_qualified`). `widest` is the size of the widest
expression under a cursor. `carrier` is an enumeration's Rust type, that of the fixed-width integer
typedef declared immediately before it in the same header; it refuses, by path and line, an
enumeration without one and a carrier that is no typedef of one of `CARRIER_WIDTHS`. `integer` is a
constant's Rust type: a fixed-width or size typedef by its name, otherwise the integer type it
denotes; it refuses any other type.
"""
from __future__ import annotations

import os
import re

from abi_libclang import (ENUM_CONSTANT, FIELD_DECL, FIRST_EXPR, FUNCTION_DECL, INTEGERS, LAST_EXPR, PARM_DECL,
                          STRUCT_DECL, T_ATOMIC, T_CONSTANT_ARRAY, T_ELABORATED, T_FUNCTION_NO_PROTO,
                          T_FUNCTION_PROTO, T_INCOMPLETE_ARRAY, T_POINTER, T_TYPEDEF, TYPEDEF_DECL, UNION_DECL,
                          VAR_DECL, Cursor, Type)
from abi_model import (CARRIER_WIDTHS, FIXED_WIDTH, LP64, POINTER_SIZE, PRIMITIVE_SIZES, Array, FnProto, FnTypedef,
                       GenerationError, Pointer, Prim, Record, Struct)


QUALIFIERS = re.compile(r"\b(volatile|_Atomic)\b")
TYPED_DECLARATIONS = frozenset({TYPEDEF_DECL, FIELD_DECL, PARM_DECL, FUNCTION_DECL, VAR_DECL})


class ModelChecks:
    """The model checks and constant typing of a `Parser`, which they read through `self`."""

    def check_model(self, children: list[Cursor]) -> None:
        """Refuse a parse target whose data model is not LP64, the model every mirror and pin assumes."""
        sizes = {}
        for cursor in children:
            name = self.clang.spelling(cursor)
            if cursor.kind == TYPEDEF_DECL and name.startswith("abi_mirrors_model_"):
                ctype = list(LP64)[int(name.removeprefix("abi_mirrors_model_"))]
                sizes[ctype] = self.clang.Type_getSizeOf(self.clang.getTypedefDeclUnderlyingType(cursor))
        if sizes != LP64:
            found = ", ".join(f"{ctype} {size}" for ctype, size in sizes.items())
            raise GenerationError(f"the parse target is not LP64 (sizes in bytes: {found}); only LP64 targets "
                                  "are mirrored")

    def carrier(self, enumeration: Cursor, previous: Cursor | None) -> str:
        """The Rust type of `enumeration`'s carrier: the fixed-width integer typedef declared immediately before
        it in the same header, which the fields and parameters holding its enumerators use; GenerationError,
        naming the enumeration's path and line, when there is none."""
        clang = self.clang
        path = clang.file_of(enumeration)
        where = f"{os.path.relpath(path, self.root)}:{clang.line_of(enumeration)}"
        first = next((clang.spelling(child) for child in clang.children(enumeration) if child.kind == ENUM_CONSTANT),
                     "no enumerator")
        if previous is None or previous.kind != TYPEDEF_DECL or clang.file_of(previous) != path:
            raise GenerationError(f"{where}: the enumeration of {first} has no carrier; declare the fixed-width "
                                  "integer typedef its fields and parameters use immediately before it")
        written = clang.getTypedefDeclUnderlyingType(previous)
        while written.kind == T_ELABORATED:
            written = clang.Type_getNamedType(written)
        spelled = clang.text(clang.getTypedefName(written)) if written.kind == T_TYPEDEF else ""
        if spelled not in CARRIER_WIDTHS:
            raise GenerationError(f"{where}: {clang.spelling(previous)}, the carrier of the enumeration of {first}, "
                                  f"is no typedef of one of {', '.join(CARRIER_WIDTHS)}")
        return FIXED_WIDTH[spelled]

    def integer(self, ctype: Type, name: str) -> str:
        """The Rust type of the constant `name` of C type `ctype`: a fixed-width or size typedef by its name,
        otherwise the integer type it denotes."""
        clang = self.clang
        while ctype.kind in (T_ELABORATED, T_TYPEDEF):
            if ctype.kind == T_ELABORATED:
                ctype = clang.Type_getNamedType(ctype)
                continue
            typedef = clang.text(clang.getTypedefName(ctype))
            if typedef in FIXED_WIDTH:
                return FIXED_WIDTH[typedef]
            ctype = clang.getTypedefDeclUnderlyingType(clang.getTypeDeclaration(ctype))
        canonical = clang.getCanonicalType(ctype)
        if canonical.kind not in INTEGERS:
            raise GenerationError(f"{name}: a constant of type {clang.text(clang.getTypeSpelling(canonical))} is not "
                                  "mirrored; constants are integers other than char and bool")
        return INTEGERS[canonical.kind]

    def widest(self, cursor: Cursor) -> int:
        """The size in bytes of the widest expression under `cursor`."""
        widths = [0]
        for child in self.clang.children(cursor):
            if FIRST_EXPR <= child.kind <= LAST_EXPR:
                widths.append(self.clang.Type_getSizeOf(self.clang.getCanonicalType(self.clang.getCursorType(child))))
            widths.append(self.widest(child))
        return max(widths)

    def check_layouts(self) -> None:
        """Refuse a struct unless `#[repr(C)]` over its modelled field types gives the compiler's layout, which
        an alignment or packing attribute changes."""
        structs = {struct.c_name: struct for struct in [*self.api.structs, *self.api.anonymous.values()]}
        layouts: dict[str, tuple[int, int]] = {}

        def layout_of(ctype) -> tuple[int, int]:
            if isinstance(ctype, Prim):
                return PRIMITIVE_SIZES[ctype.name], PRIMITIVE_SIZES[ctype.name]
            if isinstance(ctype, (Pointer, FnTypedef, FnProto)):
                return POINTER_SIZE, POINTER_SIZE
            if isinstance(ctype, Array):
                size, align = layout_of(ctype.element)
                return size * ctype.length, align
            if isinstance(ctype, Record):
                return struct_layout(structs[ctype.c_name])
            raise AssertionError(f"{ctype} by value has no layout")

        def struct_layout(struct: Struct) -> tuple[int, int]:
            if struct.c_name in layouts:
                return layouts[struct.c_name]
            offset, align, problems = 0, 1, []
            for member in struct.fields:
                size, alignment = layout_of(member.ctype)
                offset = -(-offset // alignment) * alignment
                if (offset, size) != (member.offset, member.size):
                    problems.append(f"{member.name} at {member.offset} of {member.size} bytes, repr(C) gives "
                                    f"{offset} of {size}")
                offset += size
                align = max(align, alignment)
            size = -(-offset // align) * align
            if (size, align) != (struct.size, struct.align):
                problems.append(f"size {struct.size} align {struct.align}, repr(C) gives size {size} "
                                f"align {align}")
            if problems:
                raise GenerationError(f"{struct.c_name}: the C layout is not the repr(C) layout of its fields "
                                      f"(alignment and packing attributes are not mirrored): {'; '.join(problems)}")
            layouts[struct.c_name] = (size, align)
            return size, align

        for struct in structs.values():
            struct_layout(struct)

    def refuse_qualifiers(self, cursor: Cursor, scope: str) -> None:
        """Refuse `volatile` or `_Atomic` anywhere in the type of `cursor` or of a declaration under it (a
        typedef's underlying type, a field, a parameter as written, before C adjusts an array or function
        parameter and drops its top-level and bracket qualifiers, a function or a variable), and in every typedef
        those types name, wherever it is declared: Rust has neither qualifier, only volatile and atomic access.
        A parameter's tokens are read too, because the parse drops `_Atomic` in its array brackets from its type.
        `const`, `restrict` and `static` in array brackets leave the ABI alone and are dropped."""
        clang = self.clang
        name = clang.spelling(cursor)
        where = f"{scope}.{name}" if scope and name else scope or name
        if cursor.kind in TYPED_DECLARATIONS:
            self.refuse_qualified(clang.getTypedefDeclUnderlyingType(cursor) if cursor.kind == TYPEDEF_DECL
                                  else clang.getCursorType(cursor), where)
        if cursor.kind == PARM_DECL:
            written = [token for token in clang.tokens(self.unit, cursor) if QUALIFIERS.fullmatch(token)]
            if written:
                raise GenerationError(f"{where}: {written[0]} in a parameter declaration is not mirrored")
        for child in clang.children(cursor):
            if child.kind in TYPED_DECLARATIONS or child.kind in (STRUCT_DECL, UNION_DECL):
                self.refuse_qualifiers(child, where)

    def refuse_qualified(self, ctype: Type, where: str) -> None:
        """Refuse `ctype` when it, or a type it is built from, is spelled with or carries `volatile` or
        `_Atomic`; a typedef it names is checked by its declaration, once."""
        clang = self.clang
        pending = [ctype, clang.getCanonicalType(ctype)]
        while pending:
            current = pending.pop()
            spelled = QUALIFIERS.search(clang.text(clang.getTypeSpelling(current)))
            qualifier = (spelled.group(1) if spelled else "volatile" if clang.isVolatileQualifiedType(current)
                         else "_Atomic" if current.kind == T_ATOMIC else None)
            if qualifier:
                raise GenerationError(f"{where}: type {clang.text(clang.getTypeSpelling(ctype))}: {qualifier} is "
                                      "not mirrored")
            kind = current.kind
            if kind == T_ELABORATED:
                pending.append(clang.Type_getNamedType(current))
            elif kind == T_TYPEDEF:
                name = clang.text(clang.getTypedefName(current))
                if name not in self.swept:
                    self.swept.add(name)
                    self.refuse_qualifiers(clang.getTypeDeclaration(current), "")
            elif kind == T_POINTER:
                pending.append(clang.getPointeeType(current))
            elif kind in (T_CONSTANT_ARRAY, T_INCOMPLETE_ARRAY):
                pending.append(clang.getArrayElementType(current))
            elif kind in (T_FUNCTION_PROTO, T_FUNCTION_NO_PROTO):
                pending.append(clang.getResultType(current))
                pending += [clang.getArgType(current, position) for position in range(clang.getNumArgTypes(current))]
