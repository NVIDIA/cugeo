# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import engine_layers


TABLE = textwrap.dedent(
    """
    [budget]
    warn_lines = 20
    fail_lines = 40

    [[layer]]
    id = "L0"
    strict = true
    [[layer]]
    id = "C"
    strict = true
    [[layer]]
    id = "L3"
    strict = true
    [[layer]]
    id = "D"
    strict = true
    [[layer]]
    id = "O"
    strict = false
    [[layer]]
    id = "P"
    strict = false

    [includes]
    allowed = ["cugeo/geometry/cuda/api.h"]
    forbidden_prefixes = ["cugeo/geometry/cuda/device_arena.hpp", "src/runtime/"]
    forbidden_exempt_layers = ["P"]

    [coverage]
    patterns = ["src/device/engine*", "src/device/op_*"]
    importers_of_layers = ["C", "L3", "D", "O"]

    [files]
    "src/geometry/numerics.cuh" = "L0"
    "src/device/engine.h" = "C"
    "src/device/engine_noding.cu" = "L3"
    "src/device/engine.cu" = "D"
    "src/device/op_overlay.h" = "O:overlay"
    "src/device/op_overlay.cu" = "O:overlay"
    "src/device/op_buffer.cu" = "O:buffer"
    "src/providers/overlay.cpp" = "P"
    "src/device/engine_pending.cu" = "L3"
    """
)

FILES = {
    "src/geometry/numerics.cuh": "",
    "src/device/engine.h": '#include "../geometry/numerics.cuh"\n',
    "src/device/engine_noding.cu": '#include "engine.h"\n#include "cugeo/geometry/cuda/api.h"\n',
    "src/device/engine.cu": '#include "engine.h"\n',
    "src/device/op_overlay.h": '#include "engine.h"\n',
    "src/device/op_overlay.cu": '#include "op_overlay.h"\n#include "unlisted.h"\n',
    "src/device/op_buffer.cu": '#include "engine.h"\n',
    "src/providers/overlay.cpp": (
        '#include "../device/op_overlay.h"\n#include "cugeo/geometry/cuda/device_arena.hpp"\n'
        '#include "../runtime/runtime.h"\n'
    ),
    "src/device/unlisted.h": "",
    "include/cugeo/geometry/cuda/api.h": "",
    "include/cugeo/geometry/cuda/device_arena.hpp": "",
    "src/runtime/runtime.h": "",
}


class EngineLayersTests(unittest.TestCase):
    def tree(self, files=FILES, table=TABLE, extra=""):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        package = Path(directory.name)
        for relative, text in files.items():
            path = package / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (package / engine_layers.MANIFEST_NAME).write_text(table + extra)
        return package

    def run_check(self, package):
        return engine_layers.check(package, engine_layers.load(package))

    def with_file(self, relative, text):
        files = dict(FILES)
        files[relative] = text
        return files

    def test_clean_tree_passes_and_notes_absent_entries(self):
        report = self.run_check(self.tree())
        self.assertEqual(report.failures, [])
        self.assertEqual(
            report.notes, ["src/device/engine_pending.cu: listed as L3 but not present"]
        )

    def test_lower_layer_including_a_higher_one_fails(self):
        files = self.with_file("src/device/engine.h", '#include "engine_noding.cu"\n')
        report = self.run_check(self.tree(files))
        self.assertIn(
            "src/device/engine.h (C) includes higher-layer src/device/engine_noding.cu (L3)",
            report.failures,
        )

    def test_engine_layer_including_an_operation_fails(self):
        files = self.with_file("src/device/engine.cu", '#include "op_overlay.h"\n')
        report = self.run_check(self.tree(files))
        self.assertEqual(len(report.failures), 1)
        self.assertIn("higher-layer src/device/op_overlay.h (O:overlay)", report.failures[0])

    def test_operation_including_another_operation_fails(self):
        files = self.with_file("src/device/op_buffer.cu", '#include "op_overlay.h"\n')
        report = self.run_check(self.tree(files))
        self.assertEqual(
            report.failures,
            [
                "src/device/op_buffer.cu (O:buffer) includes another operation's "
                "src/device/op_overlay.h (O:overlay)"
            ],
        )

    def test_strict_layer_including_an_unlisted_header_fails(self):
        files = self.with_file("src/device/engine_noding.cu", '#include "unlisted.h"\n')
        report = self.run_check(self.tree(files))
        self.assertEqual(len(report.failures), 1)
        self.assertIn("includes unlisted.h, which has no layer", report.failures[0])

    def test_forbidden_header_fails_outside_exempt_layers(self):
        files = self.with_file("src/device/op_overlay.h", '#include "cugeo/geometry/cuda/device_arena.hpp"\n')
        report = self.run_check(self.tree(files))
        self.assertEqual(
            report.failures,
            ["src/device/op_overlay.h (O:overlay) includes forbidden cugeo/geometry/cuda/device_arena.hpp"],
        )

    def test_include_exception_allows_and_must_stay_current(self):
        exception = textwrap.dedent(
            """
            [[exception]]
            file = "src/device/op_overlay.h"
            kind = "include"
            include = "cugeo/geometry/cuda/device_arena.hpp"
            reason = "legacy operand descriptor"
            """
        )
        files = self.with_file("src/device/op_overlay.h", '#include "cugeo/geometry/cuda/device_arena.hpp"\n')
        self.assertEqual(self.run_check(self.tree(files, extra=exception)).failures, [])
        stale = self.run_check(self.tree(extra=exception))
        self.assertEqual(len(stale.failures), 1)
        self.assertIn("no longer applies", stale.failures[0])

    def test_size_budget_warns_then_fails(self):
        warn = self.with_file("src/device/op_buffer.cu", "\n" * 25)
        report = self.run_check(self.tree(warn))
        self.assertEqual(report.failures, [])
        self.assertEqual(report.warnings, ["src/device/op_buffer.cu: 25 lines > 20"])
        fail = self.with_file("src/device/op_buffer.cu", "\n" * 45)
        report = self.run_check(self.tree(fail))
        self.assertEqual(report.failures, ["src/device/op_buffer.cu: 45 lines > 40"])

    def test_size_exception_may_only_shrink(self):
        exception = textwrap.dedent(
            """
            [[exception]]
            file = "src/device/op_buffer.cu"
            kind = "size"
            max_lines = 50
            reason = "scheduled for retirement"
            """
        )
        within = self.with_file("src/device/op_buffer.cu", "\n" * 45)
        report = self.run_check(self.tree(within, extra=exception))
        self.assertEqual(report.failures, [])
        self.assertEqual(len(report.warnings), 1)
        grown = self.with_file("src/device/op_buffer.cu", "\n" * 55)
        report = self.run_check(self.tree(grown, extra=exception))
        self.assertEqual(
            report.failures,
            ["src/device/op_buffer.cu: 55 lines, above its size exception's 50"],
        )
        report = self.run_check(self.tree(extra=exception))
        self.assertEqual(len(report.failures), 1)
        self.assertIn("remove its size exception", report.failures[0])

    def test_exception_needs_a_reason(self):
        exception = textwrap.dedent(
            """
            [[exception]]
            file = "src/device/op_buffer.cu"
            kind = "size"
            max_lines = 50
            reason = ""
            """
        )
        within = self.with_file("src/device/op_buffer.cu", "\n" * 45)
        report = self.run_check(self.tree(within, extra=exception))
        self.assertIn("exception for src/device/op_buffer.cu has no reason", report.failures)

    def test_unassigned_engine_file_fails(self):
        files = self.with_file("src/device/engine_rings.cu", '#include "engine.h"\n')
        report = self.run_check(self.tree(files))
        self.assertEqual(len(report.failures), 1)
        self.assertIn("src/device/engine_rings.cu: matches coverage pattern", report.failures[0])

    def test_assignments_are_validated(self):
        ranks = {"L0": 0, "O": 1}
        self.assertEqual(str(engine_layers.parse_assignment("O:overlay", ranks)), "O:overlay")
        with self.assertRaisesRegex(ValueError, "unknown layer"):
            engine_layers.parse_assignment("L9", ranks)
        with self.assertRaisesRegex(ValueError, "O:<operation>"):
            engine_layers.parse_assignment("O", ranks)
        with self.assertRaisesRegex(ValueError, "O:<operation>"):
            engine_layers.parse_assignment("L0:overlay", ranks)

    def test_angle_bracket_includes_are_checked(self):
        files = self.with_file("src/device/op_overlay.h", "#include <cugeo/geometry/cuda/device_arena.hpp>\n")
        self.assertEqual(
            self.run_check(self.tree(files)).failures,
            ["src/device/op_overlay.h (O:overlay) includes forbidden cugeo/geometry/cuda/device_arena.hpp"],
        )
        files = self.with_file(
            "src/device/engine_noding.cu", '#include "engine.h"\n#include <cugeo/geometry/cuda/api.h>\n'
            "#include <cuda_runtime.h>\n#include <cub/device/device_scan.cuh>\n",
        )
        self.assertEqual(self.run_check(self.tree(files)).failures, [])

    def test_relative_paths_are_judged_by_the_file_they_name(self):
        for include in ("../runtime/runtime.h", "../runtime/../runtime/runtime.h"):
            with self.subTest(include=include):
                files = self.with_file("src/device/op_overlay.cu", f'#include "{include}"\n')
                self.assertEqual(
                    self.run_check(self.tree(files)).failures,
                    [f"src/device/op_overlay.cu (O:overlay) includes forbidden {include}"],
                )
        files = self.with_file(
            "src/device/op_overlay.h", '#include "../../include/cugeo/geometry/cuda/device_arena.hpp"\n'
        )
        self.assertEqual(
            self.run_check(self.tree(files)).failures,
            ["src/device/op_overlay.h (O:overlay) includes forbidden cugeo/geometry/cuda/device_arena.hpp"],
        )
        files = self.with_file(
            "src/device/engine_noding.cu",
            '#include "../device/engine.h"\n#include "../../include/cugeo/geometry/cuda/api.h"\n',
        )
        self.assertEqual(self.run_check(self.tree(files)).failures, [])

    def test_violations_through_unlisted_headers_fail(self):
        files = dict(FILES)
        files["src/device/unlisted.h"] = '#include "op_buffer.cu"\n#include "../geometry/more.h"\n'
        files["src/geometry/more.h"] = '#include "cugeo/geometry/cuda/device_arena.hpp"\n'
        self.assertEqual(
            self.run_check(self.tree(files)).failures,
            [
                "src/device/unlisted.h: includes src/device/op_buffer.cu (O:buffer) but has no "
                f"layer in {engine_layers.MANIFEST_NAME}",
                "src/device/op_overlay.cu (O:overlay) includes another operation's "
                "src/device/op_buffer.cu (O:buffer) through src/device/unlisted.h",
                "src/device/op_overlay.cu (O:overlay) includes forbidden cugeo/geometry/cuda/device_arena.hpp "
                "through src/device/unlisted.h -> src/geometry/more.h",
            ],
        )

    def test_unlisted_includers_of_engine_files_fail(self):
        files = self.with_file("src/device/clip_rows.cu", '#include "engine.h"\n')
        files["src/geometry/relate.cuh"] = '#include "numerics.cuh"\n'
        files["src/providers/other.cpp"] = '#include "../providers/overlay.cpp"\n'
        self.assertEqual(
            self.run_check(self.tree(files)).failures,
            [
                "src/device/clip_rows.cu: includes src/device/engine.h (C) but has no layer "
                f"in {engine_layers.MANIFEST_NAME}"
            ],
        )

    def test_requires_layer_gives_the_reason_check_reports_for_each_unlisted_path(self):
        files = self.with_file("src/device/engine_rings.cu", '#include "engine.h"\n')
        files["src/device/clip_rows.cu"] = '#include "engine.h"\n'
        files["src/geometry/relate.cuh"] = '#include "numerics.cuh"\n'
        package = self.tree(files)
        table = engine_layers.load(package)
        failures = self.run_check(package).failures
        suffix = f" but has no layer in {engine_layers.MANIFEST_NAME}"
        for path in ("src/device/engine_rings.cu", "src/device/clip_rows.cu"):
            with self.subTest(path=path):
                reason = engine_layers.requires_layer(package, table, path)
                self.assertIn(f"{path}: {reason}{suffix}", failures)
        self.assertEqual(len(failures), 2)
        self.assertIsNone(engine_layers.requires_layer(package, table, "src/geometry/relate.cuh"))
        self.assertIsNone(engine_layers.requires_layer(package, table, "src/device/absent.cu"))
        self.assertIsNone(
            engine_layers.requires_layer(package, table, "include/cugeo/geometry/cuda/api.h")
        )

    def test_coverage_failures_follow_pattern_order_then_path_order(self):
        table = TABLE.replace(
            'patterns = ["src/device/engine*", "src/device/op_*"]',
            'patterns = ["src/device/op_*", "src/device/engine*"]',
        )
        files = self.with_file("src/device/op_zz.cu", "")
        files["src/device/op_yy.cu"] = ""
        files["src/device/engine_aa.cu"] = ""
        failures = self.run_check(self.tree(files, table)).failures
        self.assertEqual(
            [line.split(":")[0] for line in failures],
            ["src/device/op_yy.cu", "src/device/op_zz.cu", "src/device/engine_aa.cu"],
        )

    def test_requires_layer_names_a_table_file_as_listed(self):
        package = self.tree()
        table = engine_layers.load(package)
        self.assertEqual(
            engine_layers.requires_layer(package, table, "src/device/engine.cu"), "listed as D"
        )

    def test_a_table_without_files_is_an_error_line_and_exit_2(self):
        package = self.tree(table="[budget]\nwarn_lines = 1\nfail_lines = 2\n")
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            status = engine_layers.main(["--root", str(package)])
        self.assertEqual(status, 2)
        self.assertRegex(err.getvalue(), r"^error: .*missing layer, files\n$")

    def test_commented_out_includes_are_ignored(self):
        files = self.with_file(
            "src/device/engine.h",
            '// #include "engine_noding.cu"\n/* old:\n#include "op_overlay.h"\n*/\n'
            'const char* text = "/* not a comment";\n#include "../geometry/numerics.cuh"\n',
        )
        self.assertEqual(self.run_check(self.tree(files)).failures, [])

    def test_cugeo_geometry_cuda_engine_follows_its_layer_table(self):
        package = engine_layers.DEFAULT_PACKAGE
        report = engine_layers.check(package, engine_layers.load(package))
        self.assertEqual(report.failures, [], "\n".join(report.lines()))

    def test_the_architecture_doc_map_and_include_edges_match_the_layer_table(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = engine_layers.main([])
        self.assertEqual(status, 0, out.getvalue())

    def test_the_default_run_fails_on_a_stale_copy_of_the_architecture_doc(self):
        text = engine_layers.DEFAULT_DOC.read_text()
        edges = text.split(engine_layers.EDGES_BEGIN, 1)[1].split(engine_layers.EDGES_END, 1)[0]
        edge = next(line for line in edges.splitlines() if ": src/" in line)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        stale = Path(directory.name) / "architecture.md"
        stale.write_text(text.replace(edge + "\n", "", 1))
        out = io.StringIO()
        with mock.patch.object(engine_layers, "DEFAULT_DOC", stale), contextlib.redirect_stdout(out):
            status = engine_layers.main([])
        self.assertEqual(status, 1, out.getvalue())
        self.assertIn(f"FAIL {stale}: the include edges are stale", out.getvalue())


DOC_MAP = textwrap.dedent(
    """\
    # Engine

    ## 2.1 Map

    | Layer | File | Owns |
    |---|---|---|
    | L0 numerics | `src/geometry/numerics.cuh` | arithmetic |
    | C | `src/device/engine.h` | the interface |
    | L3 | `src/device/engine_noding.cu` | noding |
    | D | `src/device/engine.cu` | the driver |
    | O overlay | `src/device/op_overlay.h`, `src/device/op_overlay.cu` | overlay |
    | O buffer | `src/device/op_buffer.cu` | buffer |
    | P | `src/providers/overlay.cpp` | glue |

    ## 2.2 Edges

    <!-- begin include edges: generated by tools/engine_layers.py --write-doc -->
    <!-- end include edges -->

    After.
    """
)
MAP = DOC_MAP[DOC_MAP.index("| Layer |"):DOC_MAP.index("\n\n## 2.2")] + "\n"
NO_TABLE = "map: 0 rendered tables have the header Layer | File | Owns; exactly one must"
TWO_TABLES = "map: 2 rendered tables have the header Layer | File | Owns; exactly one must"


class EngineDocTests(unittest.TestCase):
    tree = EngineLayersTests.tree

    def doc(self, package, text=DOC_MAP):
        return engine_layers.write_doc(text, package, engine_layers.load(package))

    def failures(self, package, text):
        return engine_layers.check_doc(text, package, engine_layers.load(package))

    def test_written_edges_follow_the_directives_and_pass(self):
        package = self.tree()
        text = self.doc(package)
        self.assertIn(
            "D           src/device/engine.cu: src/device/engine.h\n"
            "O:buffer    src/device/op_buffer.cu: src/device/engine.h\n"
            "O:overlay   src/device/op_overlay.cu: src/device/op_overlay.h\n",
            text,
        )
        self.assertIn("C           src/device/engine.h: src/geometry/numerics.cuh\n", text)
        self.assertNotIn("engine_pending", text)
        self.assertTrue(text.endswith("<!-- end include edges -->\n\nAfter.\n"))
        self.assertEqual(self.failures(package, text), [])
        self.assertEqual(self.doc(package, text), text)
        table = engine_layers.load(package)
        table['files']['src/device/op_buffer.cu'] = 'O:long_operation'
        edges = engine_layers.include_edges(package, table)
        self.assertIn('O:long_operation src/device/op_buffer.cu:', edges)

    def test_stale_edges_fail(self):
        package = self.tree()
        text = self.doc(package)
        (package / "src/device/engine.cu").write_text('#include "engine.h"\n#include "../geometry/numerics.cuh"\n')
        self.assertEqual(
            self.failures(package, text),
            ["the include edges are stale; run `uv run python tools/engine_layers.py --write-doc`"],
        )

    def test_missing_or_repeated_markers_fail(self):
        package = self.tree()
        text = self.doc(package)
        for broken in (text.replace(engine_layers.EDGES_END, ""),
                       text + engine_layers.EDGES_BEGIN + "\n"):
            [failure] = self.failures(package, broken)
            self.assertIn("the doc needs one", failure)
            with self.assertRaises(ValueError):
                self.doc(package, broken)

    def test_a_row_with_another_layer_fails(self):
        package = self.tree()
        text = self.doc(package).replace("| O buffer | `src/device/op_buffer.cu`", "| O overlay | `src/device/op_buffer.cu`")
        self.assertEqual(
            self.failures(package, text),
            [f"map line 12: src/device/op_buffer.cu is O:buffer in {engine_layers.MANIFEST_NAME}, not O:overlay"],
        )

    def test_an_indented_row_renders_and_is_checked_like_any_row(self):
        package = self.tree()
        text = self.doc(package).replace("| O buffer | `src/device/op_buffer.cu`", "  | O overlay | `src/device/op_buffer.cu`")
        self.assertEqual(
            self.failures(package, text),
            [f"map line 12: src/device/op_buffer.cu is O:buffer in {engine_layers.MANIFEST_NAME}, not O:overlay"],
        )

    def test_a_file_the_table_does_not_list_fails(self):
        package = self.tree()
        text = self.doc(package).replace("`src/device/engine.cu` |", "`src/device/engine.cu`, `src/device/unlisted.h` |")
        self.assertEqual(
            self.failures(package, text),
            [f"map line 10: src/device/unlisted.h has no layer in {engine_layers.MANIFEST_NAME}"],
        )

    def test_a_present_table_file_missing_from_the_map_fails(self):
        package = self.tree()
        text = self.doc(package).replace("| P | `src/providers/overlay.cpp` | glue |\n", "")
        self.assertEqual(self.failures(package, text),
                         ["src/providers/overlay.cpp (P) is missing from the map table"])

    def test_a_file_in_two_rows_fails(self):
        package = self.tree()
        text = self.doc(package).replace("| P | `src/providers/overlay.cpp` | glue |",
                                         "| P | `src/providers/overlay.cpp` | glue |\n| P | `src/providers/overlay.cpp` | again |")
        self.assertEqual(self.failures(package, text), ["src/providers/overlay.cpp appears in 2 map rows"])

    def test_a_doc_without_the_map_table_fails(self):
        package = self.tree()
        text = self.doc(package).replace("| Layer | File | Owns |", "| Layer | Path | Owns |")
        self.assertEqual(self.failures(package, text), [NO_TABLE])

    def test_a_map_that_does_not_render_fails_as_no_table(self):
        package = self.tree()
        text = self.doc(package)
        hidden = {
            "an HTML comment": text.replace(MAP, "<!--\n\n" + MAP + "\n-->\n"),
            "a code fence": text.replace(MAP, "```markdown\n" + MAP + "```\n"),
            "an indented code block": text.replace(MAP, "".join("    " + line + "\n" for line in MAP.splitlines())),
            "no separator row": text.replace("| Layer | File | Owns |\n|---|---|---|\n", "| Layer | File | Owns |\n"),
        }
        for name, case in hidden.items():
            self.assertNotEqual(case, text, name)
            self.assertEqual(self.failures(package, case), [NO_TABLE], name)

    def test_a_second_rendered_map_table_fails_wherever_it_is(self):
        package = self.tree()
        text = self.doc(package)
        extra = {
            "with outer pipes": "\n| Layer | File | Owns |\n|---|---|---|\n",
            "without outer pipes": "\nLayer | File | Owns\n---|---|---\nL0 | `src/geometry/does_not_exist.cuh` | stale\n",
        }
        for name, table in extra.items():
            self.assertEqual(self.failures(package, text + table), [TWO_TABLES], name)
            inside = text.replace("\n## 2.2 Edges", "\n" + table + "\n## 2.2 Edges")
            self.assertEqual(self.failures(package, inside), [TWO_TABLES], name)

    def test_the_map_section_must_be_one_heading_and_hold_the_map(self):
        package = self.tree()
        text = self.doc(package)
        cases = {
            "a duplicate heading with closing hashes": (text + "\n## 2.1 Map ##\n",
                                                        "map: 2 headings are titled '2.1 Map'; exactly one must"),
            "an indented duplicate heading": (text + "\n   ### 2.1   Map\n",
                                              "map: 2 headings are titled '2.1 Map'; exactly one must"),
            "a setext duplicate heading": (text + "\n2.1 Map\n-------\n",
                                           "map: 2 headings are titled '2.1 Map'; exactly one must"),
            "no heading": (text.replace("## 2.1 Map\n", "## Map\n"),
                           "map: 0 headings are titled '2.1 Map'; exactly one must"),
            "the map under another heading": (
                text.replace("## 2.1 Map\n", "## 2.1 Map\n\nText.\n\n## 2.1.1 Files\n"),
                "map: the section '2.1 Map' renders 0 tables with the header Layer | File | Owns; exactly one must"),
        }
        for name, (case, failure) in cases.items():
            self.assertEqual(self.failures(package, case), [failure], name)

    def test_a_map_without_rows_fails(self):
        package = self.tree()
        text = self.doc(package).replace(MAP, "| Layer | File | Owns |\n|---|---|---|\n")
        self.assertEqual(self.failures(package, text), ["map: line 5: the Layer | File | Owns table has no rows"])

    def test_a_row_with_another_number_of_cells_or_an_empty_cell_fails(self):
        package = self.tree()
        for row in ("| P | `src/providers/overlay.cpp` | glue | extra |", "| P | `src/providers/overlay.cpp` | |"):
            text = self.doc(package).replace("| P | `src/providers/overlay.cpp` | glue |", row)
            [failure] = self.failures(package, text)
            self.assertIn("map: line 13: a Layer | File | Owns row needs 3 non-empty cells", failure)

    def test_a_lazy_continuation_line_fails(self):
        package = self.tree()
        lazy = self.doc(package).replace("| glue |\n\n", "| glue |\nsrc/device/unlisted.h\n\n")
        [failure] = self.failures(package, lazy)
        self.assertIn("map: line 14: a Layer | File | Owns row needs 3 non-empty cells", failure)

    def test_text_beside_the_backticked_paths_of_a_file_cell_fails(self):
        package = self.tree()
        for cell in ("`src/device/engine.cu`, src/device/unlisted.h", "`src/device/engine.cu` and more",
                     "`src/device/engine.cu`,`src/device/engine.h`", "src/device/engine.cu"):
            text = self.doc(package).replace("| D | `src/device/engine.cu` |", f"| D | {cell} |")
            self.assertEqual(self.failures(package, text), [
                f"map line 10: the File cell {cell!r} is not a comma-separated list of backticked paths",
                "src/device/engine.cu (D) is missing from the map table",
            ], cell)

    def test_a_layer_cell_outside_its_grammar_fails(self):
        package = self.tree()
        for cell in ("X", "O", "O nowhere", "D Driver", "(D)"):
            text = self.doc(package).replace("| D | `src/device/engine.cu` |", f"| {cell} | `src/device/engine.cu` |")
            failures = self.failures(package, text)
            self.assertIn(f"map line 10: the Layer cell {cell!r} is not `<layer id> [name]`, "
                          "or `O <operation>` for an operation", failures, cell)

    def test_a_row_for_a_deleted_file_fails_after_the_edges_are_regenerated(self):
        package = self.tree()
        (package / "src/providers/overlay.cpp").unlink()
        text = self.doc(package)
        self.assertEqual(self.failures(package, text),
                         ["map line 13: src/providers/overlay.cpp does not exist; remove its row"])
        self.assertEqual(self.failures(package, text.replace("| P | `src/providers/overlay.cpp` | glue |\n", "")), [])

    def test_the_cli_writes_the_doc_then_checks_it(self):
        package = self.tree()
        doc = package / "engine.md"
        doc.write_text(DOC_MAP)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(engine_layers.main(["--root", str(package), "--doc", str(doc)]), 1)
            self.assertIn("the include edges are stale", out.getvalue())
            self.assertEqual(engine_layers.main(["--root", str(package), "--doc", str(doc), "--write-doc"]), 0)
            self.assertEqual(engine_layers.main(["--root", str(package), "--doc", str(doc)]), 0)
        self.assertEqual(doc.read_text(), self.doc(package))


if __name__ == "__main__":
    unittest.main()
