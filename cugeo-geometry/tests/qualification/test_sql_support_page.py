# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import sql_support_page  # noqa: E402


def matrix():
    return json.loads(sql_support_page.MATRIX.read_text(encoding="utf-8"))


class SqlSupportPageTest(unittest.TestCase):
    def test_geometry_table_preserves_catalog_scope_and_semantics(self):
        catalog = json.loads(sql_support_page.OPERATIONS.read_text(encoding="utf-8"))
        page = sql_support_page.render_geometry(matrix(), catalog)
        self.assertIn(catalog["qualification"], page)
        self.assertEqual([cell.strip() for cell in page.splitlines()[2].split("|")[1:-1]],
                         ["Function", "Geometry input / signature", "Dimensions", "EMPTY", "NULL"])
        rows = {line.split("|")[1].strip(" `"):
                [cell.strip() for cell in line.split("|")[2:-1]] for line in page.splitlines()[4:]}
        self.assertEqual(set(rows), set(sql_support_page._functions(matrix())))
        operations = {entry["id"]: entry for entry in catalog["operations"]}
        for name, operation in {"ST_Distance": "spatial:distance", "ST_X": "spatial:x",
                                "ST_SetSRID": "spatial:set_srid", "ST_MakeLine": "spatial:make_line",
                                "GeometryType": "spatial:geometry_type",
                                "ST_GeometryType": "spatial:st_geometry_type"}.items():
            entry = operations[operation]
            self.assertEqual(rows[name], ["<br>".join(map(sql_support_page._text, entry["signatures"]))]
                             + [sql_support_page._text(entry[field])
                                for field in ("dimensions", "empties", "nulls")])
        for name in ("ST_Collect", "ST_KNN"):
            self.assertEqual(rows[name], ["Unrepresented"] * 4)
        self.assertEqual(rows["ST_Point"], rows["ST_MakePoint"])

    def test_geometry_table_refuses_an_unmapped_public_function(self):
        current = matrix()
        current["expressions"].append("ST_Unknown over Geometry")
        catalog = json.loads(sql_support_page.OPERATIONS.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "ST_Unknown"):
            sql_support_page.render_geometry(current, catalog)

    def test_geometry_table_refuses_duplicate_normalized_operations(self):
        for spelling in ("spatial:distance", "spatial:dis_tance"):
            catalog = json.loads(sql_support_page.OPERATIONS.read_text(encoding="utf-8"))
            distance = next(entry for entry in catalog["operations"] if entry["id"] == "spatial:distance")
            catalog["operations"].append({**distance, "id": spelling})
            with self.assertRaisesRegex(ValueError, "duplicate.*distance"):
                sql_support_page.render_geometry(matrix(), catalog)

    def test_every_matrix_entry_is_rendered(self):
        current = matrix()
        bullets = [line for line in sql_support_page.render(current).splitlines() if line.startswith("- ")]
        listed = ("statements", "relations", "scopes", "expressions", "group_key_types", "excluded")
        self.assertEqual(len(bullets), sum(len(current[key]) for key in listed))

    def test_function_index_comes_from_supported_entries(self):
        page = sql_support_page.render(matrix())
        index = page.split("## Spatial functions at a glance", 1)[1].split("## Statements", 1)[0]
        self.assertIn("`ST_DWithin`", index)
        self.assertIn("`ST_Touches`", index)
        self.assertIn("`ST_KNN`", index)

    def test_markdown_is_escaped_outside_function_names(self):
        self.assertEqual(sql_support_page._text("count(*) <-> ST_X"), r"count\(\*\) \<-\> `ST_X`")

    def test_changed_matrix_keys_fail(self):
        current = matrix()
        current["unexpected"] = []
        with self.assertRaisesRegex(ValueError, "unknown \\['unexpected'\\]"):
            sql_support_page.render(current)
        current = matrix()
        del current["excluded"]
        with self.assertRaisesRegex(ValueError, "missing \\['excluded'\\]"):
            sql_support_page.render(current)

    def test_names_with_digits_are_spatial_functions(self):
        current = matrix()
        current["expressions"].append("ST_3DDistance planar")
        page = sql_support_page.render(current)
        index = page.split("## Spatial functions at a glance", 1)[1].split("## Statements", 1)[0]
        spatial = page.split("## Spatial expressions", 1)[1].split("## Other expressions", 1)[0]
        self.assertIn("`ST_3DDistance`", index)
        self.assertIn("- `ST_3DDistance` planar", spatial)

    def test_entries_naming_geometry_without_a_function_are_spatial(self):
        page = sql_support_page.render(matrix())
        spatial = page.split("## Spatial expressions", 1)[1].split("## Other expressions", 1)[0]
        self.assertIn("declared geometry typmods", spatial)

    def test_unrecognized_function_spelling_fails(self):
        for spelling in ("st_knn lowercase", "ST_ trailing", "ST_Foo_ trailing underscore"):
            current = matrix()
            current["relations"].append(spelling)
            with self.assertRaisesRegex(ValueError, "unclassifiable function name"):
                sql_support_page.render(current)

    def test_stale_wording_and_extensions_fail(self):
        current = matrix()
        current["relations"].remove("input-free singleton")
        with self.assertRaisesRegex(ValueError, "input-free singleton"):
            sql_support_page.render(current)
        current = matrix()
        current["relations"] = [entry for entry in current["relations"] if "ST_KNN" not in entry]
        with self.assertRaisesRegex(ValueError, "ST_KNN"):
            sql_support_page.render(current)

    def test_write_rewrites_only_changed_text(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "page.md"
            sql_support_page.write(output)
            first = output.stat().st_mtime_ns
            sql_support_page.write(output)
            self.assertEqual(output.stat().st_mtime_ns, first)
            self.assertEqual(output.read_text(encoding="utf-8"), sql_support_page.render(matrix()))


if __name__ == "__main__":
    unittest.main()
