# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier lexical guard against decisions on diagnostic wording in crate production Rust.

Checks text predicates and literal comparisons on detail, message, diagnostic, error and err,
their member/accessor/display chains and simple let aliases. Assertions in test
modules are outside this policy. Byte NUL validation and dataset-row display
rewriting are allowed. This is a bounded source audit, not Rust dataflow: macros,
destructuring, helper arguments and aliases assembled through other expressions
still require review of native callers and error conversions.
"""
from pathlib import Path
import re
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
LITERALS = re.compile(r'//[^\n]*|/\*.*?\*/|r(?P<hash>\#*)".*?"(?P=hash)|"(?:\\.|[^"\\])*"', re.S)
SEEDS = {"detail", "message", "diagnostic", "error", "err"}
METHODS = r"contains|starts_with|ends_with|find|rfind|split|split_once|strip_prefix|strip_suffix|eq"
LEXICAL_LITERAL = re.compile(
    r'//[^\n]*|(?:b|c)?r(?P<hash>\#*)".*?"(?P=hash)|'
    r'''(?:b|c)?"(?:\\.|[^"\\])*"|b?'(?:\\.|[^'\\\n])' ''', re.S | re.X)


def blank_test_modules(text: str) -> str:
    masked = list(text)
    cursor = 0
    while cursor < len(text):
        start = cursor
        if text.startswith("/*", cursor):
            depth = 1
            cursor += 2
            while depth:
                delimiter = re.search(r"/\*|\*/", text[cursor:])
                if delimiter is None:
                    raise ValueError("unterminated Rust block comment")
                cursor += delimiter.end()
                depth += 1 if delimiter[0] == "/*" else -1
        else:
            literal = LEXICAL_LITERAL.match(text, cursor)
            if literal is None:
                cursor += 1
                continue
            cursor = literal.end()
        masked[start:cursor] = re.sub(r"[^\n]", " ", text[start:cursor])
    code = "".join(masked)
    output = list(text)
    modules = re.finditer(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*"
                          r"(?:#\s*\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?mod\s+\w+\s*\{", code)
    for module in modules:
        depth = 1
        end = module.end()
        while depth and end < len(code):
            depth += (code[end] == "{") - (code[end] == "}")
            end += 1
        if depth:
            raise ValueError("unterminated inline Rust test module")
        output[module.end():end - 1] = re.sub(r"[^\n]", " ", text[module.end():end - 1])
    return "".join(output)


def offences(text: str) -> list[int]:
    text = blank_test_modules(text)
    # This display transform returns only a String; no classification consumes its row text.
    text = re.sub(r"pub\(super\) fn dataset_row_diagnostic\(.*?\n\}",
                  lambda m: "\n" * m[0].count("\n"), text, flags=re.S)
    def blank(match):
        value = re.sub(r"[^\n]", " ", match[0])
        return value if match[0].startswith("/") else '""' + value[2:]
    code = LITERALS.sub(blank, text)
    names = set(SEEDS)
    aliases = re.findall(r"\blet\s+(?:mut\s+)?(\w+)\s*=\s*&?\s*"
                         r"(\w+(?:\s*\.\s*\w+(?:\s*\(\s*\))?)*)\s*;", code)
    for _ in range(len(aliases) + 1):
        added = {name for name, value in aliases if set(re.findall(r"\b\w+\b", value)) & names}
        if added <= names:
            break
        names |= added
    receiver = r"\b(?:" + "|".join(sorted(names)) + r")(?:\s*\.\s*\w+(?:\s*\(\s*\))?)*?"
    predicate = re.compile(receiver + r"\s*\.\s*(?:" + METHODS + r")\s*\(")
    findings = []
    for match in predicate.finditer(code):
        # Native Arrow checks the bounded C string, not the wording.
        if re.fullmatch(r"diagnostic\s*\.\s*message\s*\.\s*contains\s*\(", match[0]) and re.match(
                r"\s*&0\s*\)", code[match.end():]):
            continue
        findings.append(code.count("\n", 0, match.start()) + 1)
    comparison = re.compile(receiver + r'\s*(?:==|!=)\s*""')
    findings += [code.count("\n", 0, match.start()) + 1 for match in comparison.finditer(code)]
    return sorted(set(findings))


def check(root: Path) -> list[str]:
    paths = sorted(path for path in (root / "crates").rglob("*.rs")
                   if "tests" not in path.parts and not path.stem.endswith(("test", "tests")))
    if not paths or not any("CugeoGeometryCudfDiagnostic" in path.read_text() for path in paths):
        raise ValueError("no recognized Rust native diagnostic sources")
    return [f"{path.relative_to(root)}:{line}: native diagnostic wording decision"
            for path in paths for line in offences(path.read_text())]


class NativeDiagnosticPolicyTests(unittest.TestCase):
    def test_crate_native_messages_are_display_only(self):
        self.assertEqual(check(ROOT), [])

    def test_wording_decisions_and_simple_aliases_fail(self):
        for decision in [
            'detail.contains("family")',
            'error.to_string().starts_with("family")',
            'diagnostic.message.contains("family")',
            'message == "family"',
            'let wording = error.to_string(); if wording.contains("family") { recover(); }',
        ]:
            with self.subTest(decision=decision):
                self.assertTrue(offences(f"fn classify() {{ {decision} }}"))

    def test_display_serialization_and_typed_decisions_pass(self):
        self.assertEqual(offences('''
            let detail = error.to_string();
            write!(out, "{}", detail);
            let payload = serde_json::json!({"message": detail});
            if diagnostic.reason == CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL { recover(); }
            if !diagnostic.message.contains(&0) { return None; }
        '''), [])

    def test_inline_modules_preserve_surrounding_production(self):
        source = '''fn before(detail: &str) { detail.contains("before"); }
#[cfg(test)] mod first {
    fn test(message: &str) { if true { message.contains("inside"); } }
    /* nested /* } */ { */
    const TEXT: &str = r###"} { \""###;
    const BRACE: char = '}';
    // }
}
fn between(error: &str) { error.starts_with("between"); }
#[cfg(test)] #[allow(dead_code)] pub(crate) mod second { fn test() { diagnostic.message.contains("inside"); } }
fn after(detail: &str) { detail.contains("after"); }
'''
        self.assertEqual(offences(source), [1, 9, 11])
        self.assertEqual(blank_test_modules(source).count("\n"), source.count("\n"))

    def test_unterminated_test_module_fails(self):
        for source in ['#[cfg(test)] mod tests {', '/* unclosed']:
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "unterminated"):
                offences(source)

    def test_missing_empty_and_unrecognized_sources_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "no recognized"):
                check(root)
            source = root / "crates/fixture/src/lib.rs"
            source.parent.mkdir(parents=True)
            for text in ["", "fn unrelated() {}"]:
                source.write_text(text)
                with self.assertRaisesRegex(ValueError, "no recognized"):
                    check(root)
