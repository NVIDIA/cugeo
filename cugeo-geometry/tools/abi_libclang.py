# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The libclang binding, through ctypes, that tools/abi_mirrors.py parses headers with.

`Clang()` loads libclang from LIBCLANG_PATH (a file or directory, as for bindgen), else from
`llvm-config --libdir`, else the newest `libclang*.so*` under the usual library directories, binds
each entry point it uses as a method without the `clang_` prefix, and calibrates. It raises
`abi_model.GenerationError` when no library is found or it cannot be loaded, an entry point is
missing, or the library numbers a cursor, type, calling-convention, visibility, linkage, evaluation
or diagnostic-severity kind, a FIRST_/LAST_ kind range or a `BUILTINS` type kind otherwise than the
constants here (`Clang.calibrate`). `Cursor`, `Type`, `String`, `Location`, `Range` and `Token` are
libclang's structs passed by value, and `Unsaved` is `CXUnsavedFile`, passed by pointer; `VISITOR`
and `FIELD_VISITOR` are the callback types of `clang_visitChildren` and `clang_Type_visitFields`.
`Clang.text` disposes the string it reads. `Clang.open` and `Clang.parse` return an index and a
translation unit the caller disposes (`disposeTranslationUnit`, then `disposeIndex`); `parse` raises
`GenerationError` on an error diagnostic and disposes both.
"""
from __future__ import annotations

import ctypes
import glob
import os
from pathlib import Path
import re
import subprocess
import tempfile

from abi_model import GenerationError


class String(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("flags", ctypes.c_uint)]


class Cursor(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_int), ("xdata", ctypes.c_int), ("data", ctypes.c_void_p * 3)]


class Type(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_int), ("data", ctypes.c_void_p * 2)]


class Location(ctypes.Structure):
    _fields_ = [("ptr_data", ctypes.c_void_p * 2), ("int_data", ctypes.c_uint)]


class Range(ctypes.Structure):
    _fields_ = [("ptr_data", ctypes.c_void_p * 2), ("begin", ctypes.c_uint), ("end", ctypes.c_uint)]


class Token(ctypes.Structure):
    _fields_ = [("int_data", ctypes.c_uint * 4), ("ptr_data", ctypes.c_void_p)]


class Unsaved(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("contents", ctypes.c_char_p), ("length", ctypes.c_ulong)]


VISITOR = ctypes.CFUNCTYPE(ctypes.c_int, Cursor, Cursor, ctypes.py_object)
FIELD_VISITOR = ctypes.CFUNCTYPE(ctypes.c_int, Cursor, ctypes.py_object)


# CXCursorKind, CXTypeKind, CXCallingConv, CXVisibilityKind, CXLinkageKind, CXEvalResultKind and
# CXDiagnosticSeverity values of libclang 18; Clang.calibrate checks every one, each FIRST_/LAST_ range and
# BUILTINS against the loaded library.
STRUCT_DECL, UNION_DECL, ENUM_DECL, FIELD_DECL, ENUM_CONSTANT = 2, 3, 5, 6, 7
FUNCTION_DECL, VAR_DECL, PARM_DECL, TYPEDEF_DECL, MACRO_DEFINITION = 8, 9, 10, 20, 501
MACRO_EXPANSION, INCLUSION_DIRECTIVE = 502, 503
FIRST_REF, LAST_REF, FIRST_EXPR, LAST_EXPR = 40, 51, 100, 199
FIRST_ATTR, LAST_ATTR, UNEXPOSED_ATTR, VISIBILITY_ATTR, WARN_UNUSED_RESULT_ATTR = 400, 499, 400, 417, 440
CALLING_CONVENTION_C, VISIBILITY_DEFAULT, LINKAGE_EXTERNAL = 1, 3, 4
T_VOID, T_POINTER, T_RECORD, T_TYPEDEF = 2, 101, 105, 107
T_FUNCTION_NO_PROTO, T_FUNCTION_PROTO, T_CONSTANT_ARRAY, T_INCOMPLETE_ARRAY, T_ELABORATED = 110, 111, 112, 114, 119
T_ATOMIC = 177
EVAL_INT = 1
PARSE_DETAILED_PREPROCESSING_RECORD, PARSE_SKIP_FUNCTION_BODIES = 0x01, 0x40
DIAGNOSTIC_ERROR = 3
CALIBRATED_BUILTINS = {
    "_Bool": "bool", "signed char": "i8", "unsigned char": "u8", "short": "i16", "unsigned short": "u16",
    "int": "i32", "unsigned int": "u32", "long": "i64", "unsigned long": "u64", "long long": "i64",
    "unsigned long long": "u64", "float": "f32", "double": "f64", "char": "c_char",
}
BUILTINS = {
    4: "c_char", 13: "c_char", 5: "u8", 14: "i8", 8: "u16", 16: "i16", 9: "u32", 17: "i32",
    10: "u64", 18: "i64", 11: "u64", 19: "i64", 21: "f32", 22: "f64", 3: "bool",
}
INTEGERS = {kind: rust for kind, rust in BUILTINS.items() if rust not in ("c_char", "bool", "f32", "f64")}


def _candidates() -> list[Path]:
    configured = os.environ.get("LIBCLANG_PATH")
    if configured:
        path = Path(configured)
        return [path] if path.is_file() else sorted(path.glob("libclang*.so*"))
    found: list[Path] = []
    for config in ("llvm-config", *sorted(glob.glob("/usr/bin/llvm-config-*"))):
        try:
            libdir = subprocess.run([config, "--libdir"], check=True, capture_output=True, text=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):  # fail-open-ok: the next location is tried
            continue
        found += sorted(Path(libdir).glob("libclang*.so*"))
    for directory in ("/usr/lib/llvm-*/lib", "/usr/lib64/llvm*/lib", "/usr/lib/x86_64-linux-gnu",
                      "/usr/lib/aarch64-linux-gnu", "/usr/lib64", "/usr/local/lib"):
        for match in sorted(glob.glob(directory)):
            found += sorted(Path(match).glob("libclang*.so*"))
    return found


def _version(path: Path) -> tuple[int, ...]:
    numbers = re.findall(r"\d+", path.name) or re.findall(r"llvm-?(\d+)", str(path))
    return tuple(int(number) for number in numbers)


def find_libclang() -> Path | None:
    """The libclang shared library `Clang` loads, or None when no candidate exists. Loads nothing."""
    libraries = [path for path in _candidates() if "libclang-cpp" not in path.name]
    return max(libraries, key=_version) if libraries else None


class Clang:
    """The libclang entry points the parse uses, loaded once."""

    def __init__(self) -> None:
        path = find_libclang()
        if path is None:
            raise GenerationError("libclang not found; set LIBCLANG_PATH to the library or its directory")
        try:
            self.library = ctypes.CDLL(str(path))
        except OSError as error:
            raise GenerationError(f"cannot load libclang {path}: {error}") from error
        self.path = path
        signatures = {
            "clang_createIndex": (ctypes.c_void_p, [ctypes.c_int, ctypes.c_int]),
            "clang_disposeIndex": (None, [ctypes.c_void_p]),
            "clang_parseTranslationUnit": (ctypes.c_void_p, [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_int,
                ctypes.POINTER(Unsaved), ctypes.c_uint, ctypes.c_uint]),
            "clang_disposeTranslationUnit": (None, [ctypes.c_void_p]),
            "clang_getNumDiagnostics": (ctypes.c_uint, [ctypes.c_void_p]),
            "clang_getDiagnostic": (ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_uint]),
            "clang_getDiagnosticSeverity": (ctypes.c_int, [ctypes.c_void_p]),
            "clang_formatDiagnostic": (String, [ctypes.c_void_p, ctypes.c_uint]),
            "clang_disposeDiagnostic": (None, [ctypes.c_void_p]),
            "clang_getTranslationUnitCursor": (Cursor, [ctypes.c_void_p]),
            "clang_visitChildren": (ctypes.c_uint, [Cursor, VISITOR, ctypes.py_object]),
            "clang_getCString": (ctypes.c_char_p, [String]),
            "clang_disposeString": (None, [String]),
            "clang_getCursorSpelling": (String, [Cursor]),
            "clang_getCursorType": (Type, [Cursor]),
            "clang_getCursorLocation": (Location, [Cursor]),
            "clang_getCursorExtent": (Range, [Cursor]),
            "clang_getSpellingLocation": (None, [
                Location, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint),
                ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]),
            "clang_getFileName": (String, [ctypes.c_void_p]),
            "clang_isCursorDefinition": (ctypes.c_uint, [Cursor]),
            "clang_Cursor_isBitField": (ctypes.c_uint, [Cursor]),
            "clang_Cursor_isAnonymous": (ctypes.c_uint, [Cursor]),
            "clang_Cursor_isAnonymousRecordDecl": (ctypes.c_uint, [Cursor]),
            "clang_Type_visitFields": (ctypes.c_uint, [Type, FIELD_VISITOR, ctypes.py_object]),
            "clang_Cursor_isMacroFunctionLike": (ctypes.c_uint, [Cursor]),
            "clang_Cursor_isMacroBuiltin": (ctypes.c_uint, [Cursor]),
            "clang_Cursor_getNumArguments": (ctypes.c_int, [Cursor]),
            "clang_Cursor_getArgument": (Cursor, [Cursor, ctypes.c_uint]),
            "clang_Cursor_getOffsetOfField": (ctypes.c_longlong, [Cursor]),
            "clang_Cursor_Evaluate": (ctypes.c_void_p, [Cursor]),
            "clang_EvalResult_getKind": (ctypes.c_int, [ctypes.c_void_p]),
            "clang_EvalResult_isUnsignedInt": (ctypes.c_uint, [ctypes.c_void_p]),
            "clang_EvalResult_getAsUnsigned": (ctypes.c_ulonglong, [ctypes.c_void_p]),
            "clang_EvalResult_getAsLongLong": (ctypes.c_longlong, [ctypes.c_void_p]),
            "clang_EvalResult_dispose": (None, [ctypes.c_void_p]),
            "clang_getEnumConstantDeclValue": (ctypes.c_longlong, [Cursor]),
            "clang_getEnumConstantDeclUnsignedValue": (ctypes.c_ulonglong, [Cursor]),
            "clang_getEnumDeclIntegerType": (Type, [Cursor]),
            "clang_getFunctionTypeCallingConv": (ctypes.c_int, [Type]),
            "clang_getCursorVisibility": (ctypes.c_int, [Cursor]),
            "clang_getCursorLinkage": (ctypes.c_int, [Cursor]),
            "clang_getTypedefDeclUnderlyingType": (Type, [Cursor]),
            "clang_getTypeDeclaration": (Cursor, [Type]),
            "clang_getTypeSpelling": (String, [Type]),
            "clang_getTypedefName": (String, [Type]),
            "clang_getCanonicalType": (Type, [Type]),
            "clang_getPointeeType": (Type, [Type]),
            "clang_getArrayElementType": (Type, [Type]),
            "clang_getArraySize": (ctypes.c_longlong, [Type]),
            "clang_getResultType": (Type, [Type]),
            "clang_getNumArgTypes": (ctypes.c_int, [Type]),
            "clang_getArgType": (Type, [Type, ctypes.c_uint]),
            "clang_isFunctionTypeVariadic": (ctypes.c_uint, [Type]),
            "clang_isConstQualifiedType": (ctypes.c_uint, [Type]),
            "clang_isVolatileQualifiedType": (ctypes.c_uint, [Type]),
            "clang_Type_getNamedType": (Type, [Type]),
            "clang_Type_getSizeOf": (ctypes.c_longlong, [Type]),
            "clang_Type_getAlignOf": (ctypes.c_longlong, [Type]),
            "clang_tokenize": (None, [
                ctypes.c_void_p, Range, ctypes.POINTER(ctypes.POINTER(Token)), ctypes.POINTER(ctypes.c_uint)]),
            "clang_getTokenSpelling": (String, [ctypes.c_void_p, Token]),
            "clang_disposeTokens": (None, [ctypes.c_void_p, ctypes.POINTER(Token), ctypes.c_uint]),
        }
        for name, (result, arguments) in signatures.items():
            try:
                function = getattr(self.library, name)
            except AttributeError as error:
                raise GenerationError(f"{path} lacks {name}") from error
            function.restype = result
            function.argtypes = arguments
            setattr(self, name.removeprefix("clang_"), function)
        self.calibrate()

    def calibrate(self) -> None:
        """Raise GenerationError unless this libclang numbers every constant above (each cursor, type, calling
        convention, visibility, linkage, evaluation and diagnostic-severity kind, and the BUILTINS kind of each
        builtin type, plain `char` under both `-fsigned-char` and `-funsigned-char`) as the generator reads it,
        each FIRST_/LAST_ range holds the reference, expression and attribute kinds observed and no other
        calibrated kind, a function type's attribute is spelled `__attribute__` in its canonical type, and an
        array parameter's bracket qualifier is spelled in its type."""
        source = (
            "#include <stddef.h>\n"
            "#define ABI_MIRRORS_MACRO 1\n"
            "typedef unsigned abi_mirrors_word;\n"
            "typedef void (*abi_mirrors_noreturn)(void) __attribute__((noreturn));\n"
            "struct abi_mirrors_struct { int field; void *pointer; int array[2]; abi_mirrors_word word;\n"
            "  struct abi_mirrors_struct *self; _Atomic int atomic; int aligned __attribute__((aligned(8)));\n"
            "  int flexible[]; };\n"
            "union abi_mirrors_union { int member; };\n"
            "enum abi_mirrors_enum { ABI_MIRRORS_ENUMERATOR = 1, ABI_MIRRORS_REFERENCE = ABI_MIRRORS_ENUMERATOR };\n"
            "extern int abi_mirrors_variable;\n"
            "static const int abi_mirrors_integer = ABI_MIRRORS_MACRO;\n"
            "static const double abi_mirrors_real = 0.5;\n"
            "void abi_mirrors_function(int parameter);\n"
            "void abi_mirrors_unprototyped();\n"
            "void abi_mirrors_qualified(int values[volatile 2]);\n"
            '__attribute__((visibility("hidden"))) void abi_mirrors_hidden(void);\n'
            "static void abi_mirrors_static(void);\n"
            "int abi_mirrors_result(void) __attribute__((warn_unused_result));\n"
            "void abi_mirrors_unexposed(void) __attribute__((cold));\n"
            "struct abi_mirrors_builtins { "
            + " ".join(f"{ctype} field_{position};" for position, ctype in enumerate(CALIBRATED_BUILTINS)) + " };\n")
        index, unit = self.parse(source, ["-x", "c", "-std=c11", "-fsigned-char"])
        try:
            top = [cursor for cursor in self.children(self.getTranslationUnitCursor(unit))
                   if self.file_of(cursor).endswith("abi_mirrors_unsaved.c")]
            found = {}
            for cursor in top:
                found.setdefault(self.spelling(cursor), cursor)
            try:
                macro = sorted((self.line_of(cursor), cursor.kind) for cursor in top
                               if self.spelling(cursor) == "ABI_MIRRORS_MACRO")
                struct = {self.spelling(member): member for member in self.children(found["abi_mirrors_struct"])}
                enumerators = self.children(found["abi_mirrors_enum"])
                function = found["abi_mirrors_function"]
                qualified = self.Cursor_getArgument(found["abi_mirrors_qualified"], 0)
                integer, real = found["abi_mirrors_integer"], found["abi_mirrors_real"]
                references = self.children(struct["word"])
                expressions = self.children(enumerators[0]) + self.children(enumerators[1])
                aligned = self.attributes(struct["aligned"])
                inclusion, definition, expansion = found["stddef.h"].kind, macro[0][1], macro[-1][1]
            except (KeyError, IndexError) as error:
                raise GenerationError(f"libclang {self.path} does not expose the calibration declarations: "
                                      f"{error!r}") from error
            function_type = self.getCanonicalType(self.getCursorType(function))
            noreturn = self.getCanonicalType(self.getPointeeType(
                self.getTypedefDeclUnderlyingType(found["abi_mirrors_noreturn"])))
            word = self.getCursorType(struct["word"])
            observed = {
                "INCLUSION_DIRECTIVE": (inclusion, INCLUSION_DIRECTIVE),
                "MACRO_DEFINITION": (definition, MACRO_DEFINITION),
                "MACRO_EXPANSION": (expansion, MACRO_EXPANSION),
                "TYPEDEF_DECL": (found["abi_mirrors_noreturn"].kind, TYPEDEF_DECL),
                "STRUCT_DECL": (found["abi_mirrors_struct"].kind, STRUCT_DECL),
                "FIELD_DECL": (struct["field"].kind, FIELD_DECL),
                "UNION_DECL": (found["abi_mirrors_union"].kind, UNION_DECL),
                "ENUM_DECL": (found["abi_mirrors_enum"].kind, ENUM_DECL),
                "ENUM_CONSTANT": (enumerators[0].kind, ENUM_CONSTANT),
                "VAR_DECL": (found["abi_mirrors_variable"].kind, VAR_DECL),
                "FUNCTION_DECL": (function.kind, FUNCTION_DECL),
                "PARM_DECL": (self.Cursor_getArgument(function, 0).kind, PARM_DECL),
                "T_FUNCTION_PROTO": (function_type.kind, T_FUNCTION_PROTO),
                "T_FUNCTION_NO_PROTO": (self.getCursorType(found["abi_mirrors_unprototyped"]).kind,
                                        T_FUNCTION_NO_PROTO),
                "int": (self.getArgType(function_type, 0).kind, 17),
                "T_VOID": (self.getResultType(function_type).kind, T_VOID),
                "T_POINTER": (self.getCursorType(struct["pointer"]).kind, T_POINTER),
                "T_CONSTANT_ARRAY": (self.getCursorType(struct["array"]).kind, T_CONSTANT_ARRAY),
                "T_INCOMPLETE_ARRAY": (self.getCursorType(struct["flexible"]).kind, T_INCOMPLETE_ARRAY),
                "T_ELABORATED": (word.kind, T_ELABORATED),
                "T_TYPEDEF": (self.Type_getNamedType(word).kind, T_TYPEDEF),
                "T_ATOMIC": (self.getCursorType(struct["atomic"]).kind, T_ATOMIC),
                "T_RECORD": (self.getCanonicalType(self.getCursorType(found["abi_mirrors_struct"])).kind, T_RECORD),
                "CALLING_CONVENTION_C": (self.getFunctionTypeCallingConv(function_type), CALLING_CONVENTION_C),
                "VISIBILITY_DEFAULT": (self.getCursorVisibility(function), VISIBILITY_DEFAULT),
                "LINKAGE_EXTERNAL": (self.getCursorLinkage(function), LINKAGE_EXTERNAL),
                "VISIBILITY_ATTR": (self.attributes(found["abi_mirrors_hidden"]), [VISIBILITY_ATTR]),
                "WARN_UNUSED_RESULT_ATTR": (self.attributes(found["abi_mirrors_result"]), [WARN_UNUSED_RESULT_ATTR]),
                "UNEXPOSED_ATTR": (self.attributes(found["abi_mirrors_unexposed"]), [UNEXPOSED_ATTR]),
                "EVAL_INT": (self.evaluation_kind(integer), EVAL_INT),
            }
            distinct = {
                "hidden visibility": (self.getCursorVisibility(found["abi_mirrors_hidden"]), VISIBILITY_DEFAULT),
                "internal linkage": (self.getCursorLinkage(found["abi_mirrors_static"]), LINKAGE_EXTERNAL),
                "a floating constant's evaluation": (self.evaluation_kind(real), EVAL_INT),
            }
            spelled = {"a noreturn function type": (self.text(self.getTypeSpelling(noreturn)), "__attribute__"),
                       "an array parameter with a volatile bracket": (
                           self.text(self.getTypeSpelling(self.getCursorType(qualified))), "volatile"),
                       "an atomic field": (self.text(self.getTypeSpelling(self.getCursorType(struct["atomic"]))),
                                           "_Atomic")}
            ranges = {"reference": (FIRST_REF, LAST_REF), "expression": (FIRST_EXPR, LAST_EXPR),
                      "attribute": (FIRST_ATTR, LAST_ATTR)}
            classes = {
                "reference": [child.kind for child in references],
                "expression": [child.kind for child in expressions],
                "attribute": aligned + observed["VISIBILITY_ATTR"][0] + observed["UNEXPOSED_ATTR"][0],
                "declaration or preprocessing": [inclusion, definition, expansion, STRUCT_DECL, UNION_DECL, ENUM_DECL,
                                                 FIELD_DECL, ENUM_CONSTANT, FUNCTION_DECL, VAR_DECL, PARM_DECL,
                                                 TYPEDEF_DECL],
            }
            builtins = {ctype: self.getCursorType(member).kind for member, ctype
                        in zip(self.children(found["abi_mirrors_builtins"]), CALIBRATED_BUILTINS)}
        finally:
            self.disposeTranslationUnit(unit)
            self.disposeIndex(index)
        index, unit = self.parse("struct abi_mirrors_char { char plain; };\n",
                                 ["-x", "c", "-std=c11", "-funsigned-char"])
        try:
            plain = [self.getCursorType(member).kind for cursor in self.children(self.getTranslationUnitCursor(unit))
                     if self.spelling(cursor) == "abi_mirrors_char" for member in self.children(cursor)]
        finally:
            self.disposeTranslationUnit(unit)
            self.disposeIndex(index)
        unsigned_char = plain[0] if plain else None
        for ctype, rust in CALIBRATED_BUILTINS.items():
            observed[ctype] = (BUILTINS.get(builtins.get(ctype)), rust)
        observed["char under -funsigned-char"] = (BUILTINS.get(unsigned_char), "c_char")
        distinct["char under -funsigned-char"] = (unsigned_char, builtins.get("char"))
        severities = self.severities("#warning abi_mirrors_warning\n#error abi_mirrors_error\n")
        observed["DIAGNOSTIC_ERROR"] = (severities.get("abi_mirrors_error"), DIAGNOSTIC_ERROR)
        warning = severities.get("abi_mirrors_warning")
        wrong = [f"{name} is {got}, not {expected}" for name, (got, expected) in observed.items() if got != expected]
        wrong += [f"{name} is {got}, the value of the default" for name, (got, other) in distinct.items()
                  if got == other]
        if warning is None or warning >= DIAGNOSTIC_ERROR:
            wrong.append(f"a warning's severity is {warning}, not below DIAGNOSTIC_ERROR {DIAGNOSTIC_ERROR}")
        wrong += [f"{name} is spelled {text!r}, without {word!r}" for name, (text, word) in spelled.items()
                  if word not in text]
        for range_name, (low, high) in ranges.items():
            for kind_class, kinds in classes.items():
                for kind in kinds:
                    if (low <= kind <= high) != (kind_class == range_name):
                        side = "inside" if low <= kind <= high else "outside"
                        wrong.append(f"{kind_class} kind {kind} is {side} the {range_name} range {low}..{high}")
            if not classes[range_name]:
                wrong.append(f"no {range_name} kind was observed")
        if wrong:
            raise GenerationError(f"libclang {self.path} does not number its API as the generator reads it: "
                                  + "; ".join(wrong))

    def evaluation_kind(self, cursor: Cursor) -> int | None:
        result = self.Cursor_Evaluate(cursor)
        if not result:
            return None
        try:
            return self.EvalResult_getKind(result)
        finally:
            self.EvalResult_dispose(result)

    def severities(self, source: str) -> dict[str, int]:
        """The severity of each diagnostic of `source`, by the last word of its message."""
        index, unit = self.open(source, ["-x", "c", "-std=c11"])
        try:
            return {message.split()[-1]: severity for message, severity in self.diagnostics(unit)}
        finally:
            self.disposeTranslationUnit(unit)
            self.disposeIndex(index)

    def text(self, value: String) -> str:
        raw = self.getCString(value)
        self.disposeString(value)
        return raw.decode() if raw else ""

    def children(self, cursor: Cursor) -> list[Cursor]:
        found: list[Cursor] = []

        def visit(child, _parent, _data):
            found.append(child)
            return 1  # CXChildVisit_Continue

        self.visitChildren(cursor, VISITOR(visit), None)
        return found

    def fields(self, record: Type) -> list[str]:
        """The name of every field of `record`, as the compiler lays it out; an anonymous member's is empty."""
        found: list[str] = []

        def visit(member, _data):
            found.append(self.spelling(member))
            return 1  # CXVisit_Continue

        self.Type_visitFields(record, FIELD_VISITOR(visit), None)
        return found

    def spelling(self, cursor: Cursor) -> str:
        return self.text(self.getCursorSpelling(cursor))

    def attributes(self, cursor: Cursor) -> list[int]:
        """The cursor kind of every attribute written on `cursor`."""
        return [child.kind for child in self.children(cursor) if FIRST_ATTR <= child.kind <= LAST_ATTR]

    def line_of(self, cursor: Cursor) -> int:
        line = ctypes.c_uint()
        self.getSpellingLocation(self.getCursorLocation(cursor), None, ctypes.byref(line), None, None)
        return line.value

    def file_of(self, cursor: Cursor) -> str:
        handle = ctypes.c_void_p()
        self.getSpellingLocation(self.getCursorLocation(cursor), ctypes.byref(handle), None, None, None)
        return os.path.realpath(self.text(self.getFileName(handle))) if handle.value else ""

    def tokens(self, unit, cursor: Cursor) -> list[str]:
        pointer = ctypes.POINTER(Token)()
        count = ctypes.c_uint()
        self.tokenize(unit, self.getCursorExtent(cursor), ctypes.byref(pointer), ctypes.byref(count))
        spelled = [self.text(self.getTokenSpelling(unit, pointer[index])) for index in range(count.value)]
        self.disposeTokens(unit, pointer, count)
        return spelled

    def open(self, source: str, arguments: list[str]):
        """Parse `source` as an unsaved C file, whatever its diagnostics; the caller disposes both handles."""
        name = os.path.join(tempfile.gettempdir(), "abi_mirrors_unsaved.c").encode()
        encoded = source.encode()
        unsaved = (Unsaved * 1)(Unsaved(name, encoded, len(encoded)))
        argv = (ctypes.c_char_p * len(arguments))(*[argument.encode() for argument in arguments])
        index = self.createIndex(0, 0)
        unit = self.parseTranslationUnit(index, name, argv, len(arguments), unsaved, 1,
                                         PARSE_DETAILED_PREPROCESSING_RECORD | PARSE_SKIP_FUNCTION_BODIES)
        if not unit:
            self.disposeIndex(index)
            raise GenerationError(f"libclang {self.path} could not parse the headers")
        return index, unit

    def diagnostics(self, unit) -> list[tuple[str, int]]:
        """Each diagnostic of `unit`, formatted, with its severity."""
        found = []
        for position in range(self.getNumDiagnostics(unit)):
            diagnostic = self.getDiagnostic(unit, position)
            found.append((self.text(self.formatDiagnostic(diagnostic, 0)), self.getDiagnosticSeverity(diagnostic)))
            self.disposeDiagnostic(diagnostic)
        return found

    def parse(self, source: str, arguments: list[str]):
        """Parse `source` as an unsaved C file; raise on any error diagnostic."""
        index, unit = self.open(source, arguments)
        errors = [message for message, severity in self.diagnostics(unit) if severity >= DIAGNOSTIC_ERROR]
        if errors:
            self.disposeTranslationUnit(unit)
            self.disposeIndex(index)
            raise GenerationError("header parse failed:\n" + "\n".join(errors))
        return index, unit
