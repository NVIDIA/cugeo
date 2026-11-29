# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Service-free checks of the SQL the pilot capture helper renders and of the authored stage SQL."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pyarrow as pa

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import pilot_parcel_file_fixture as parcel  # noqa: E402
import pilot_reference_capture as capture  # noqa: E402
import pilot_workflow_inputs as inputs  # noqa: E402
import staged_sql  # noqa: E402
import pilot_site_file_fixture as site  # noqa: E402


class RenderedSql(unittest.TestCase):
    def source(self, name: str = "admin_boundary", text: str | None = "Région d'A",
               kind: str = "text", nullable: bool = False, area: float = 0.1 + 0.2) -> capture.Source:
        table = pa.Table.from_pylist([{"admin_id": 1, "admin_name": text, "area": area,
                                      "geometry": inputs.wkb.polygon([])}],
                                     schema=pa.schema((pa.field("admin_id", pa.int64()),
                                                       pa.field("admin_name", pa.string(), nullable),
                                                       pa.field("area", pa.float64()),
                                                       pa.field("geometry", pa.binary()))))
        return capture.Source(name, table, (("admin_id", "bigint"), ("admin_name", kind),
                                            ("area", "double precision"), ("geometry", "bytea")))

    def test_nullable_scalars_and_doubles_load_exactly(self):
        """A NULL in a nullable field loads as NULL; a double loads as its shortest round-trip literal."""
        script = capture.load_sql((self.source(text=None, nullable=True),))
        self.assertIn("VALUES (1, NULL, 0.30000000000000004::double precision, decode(", script)
        self.assertIn('"area" double precision', script)

    def test_load_sql_quotes_text_and_names_the_typed_columns(self):
        statement = capture.load_sql((self.source(),))
        self.assertIn("'Région d''A'", statement)
        self.assertIn('CREATE TABLE "admin_boundary"', statement)
        self.assertIn('"admin_name" text', statement)

    def test_invalid_sources_are_refused(self):
        for source in (self.source(text=None), self.source(text="bad\x00text"),
                       self.source(area=float("nan")), self.source(kind="varchar"),
                       self.source(name="bad-name")):
            with self.subTest(source=source.name), self.assertRaises(ValueError):
                capture.load_sql((source,))
        with self.assertRaises(ValueError):
            capture.load_sql((self.source(), self.source()))
        with self.assertRaises(ValueError):
            capture.load_sql(())

    def test_stage_sql_refuses_a_declaration_that_differs_from_its_schema(self):
        fields = (("group", pa.int64()), ("segment_id", pa.int64()), ("selected", pa.bool_()))
        native = ("bigint", "bigint", "boolean", "geometry")
        schema = pa.schema((pa.field("group", pa.int64(), nullable=False),
                            pa.field("segment_id", pa.int64()), pa.field("selected", pa.bool_()),
                            pa.field("geometry", pa.binary())))
        self.assertIn('"group"', capture.stage_sql("CREATE TEMP VIEW fixture", "fixture", fields, native, schema))
        duplicate = pa.schema((pa.field("geometry", pa.int64()), pa.field("geometry", pa.binary())))
        for declared in ((fields, ("text", *native[1:]), schema),
                         (fields[:-1], native, schema),
                         (fields, native, schema.set(0, pa.field("group", pa.int32(), nullable=False))),
                         ((("geometry", pa.int64()),), ("bigint", "geometry"), duplicate)):
            with self.subTest(declared=declared), self.assertRaises(ValueError):
                capture.stage_sql("setup", "fixture", *declared)


class AuthoredStages(unittest.TestCase):
    def test_select_bytes_and_dependency_order_survive_extraction(self):
        for owner, prefix, names in ((parcel, "parcel", ("bounds", "study", *parcel.STAGES)),
                                     (site, "site", site.STAGES)):
            for _, inset, *_ in owner.CASES:
                with self.subTest(workflow=prefix, inset=inset):
                    queries = owner.stage_queries(inset)
                    self.assertEqual(tuple(name for name, _ in queries), names)
                    rebuilt = ";\n\n".join(f"CREATE TEMP VIEW {prefix}_{name} AS\n{query}"
                                            for name, query in queries)
                    self.assertEqual(rebuilt, owner.sql_asset("staged.sql", inset))

        import insurance_flood_file_fixture as insurance
        import zip_stop_counts_file_fixture as zip_counts
        for _, threshold, _ in insurance.CASES:
            script = insurance.sql_asset("staged.sql", threshold)
            views = tuple(f"insurance_{stage}" for stage in insurance.STAGES)
            queries = staged_sql.stage_queries(script, views)
            self.assertEqual(";\n\n".join(f"CREATE TEMP VIEW {view} AS\n{query}"
                                            for view, query in queries), script)
        import flood_exposure_file_fixture as flood
        for _, radius, *_ in flood.CASES:
            script = flood.sql_asset("staged.sql", radius)
            queries = flood.stage_queries(radius)
            self.assertEqual(";\n\n".join(f"CREATE TEMP VIEW flood_{name} AS\n{query}"
                                            for name, query in queries), script)
        for _, threshold, _ in insurance.CASES:
            self.assertEqual(insurance.stage_queries(threshold), tuple(
                (view.removeprefix("insurance_"), query) for view, query in staged_sql.stage_queries(
                    insurance.sql_asset("staged.sql", threshold),
                    tuple(f"insurance_{stage}" for stage in insurance.STAGES))))
        for state in zip_counts.CASES:
            script = zip_counts.sql_asset("staged.sql", state)
            queries = staged_sql.stage_queries(script, zip_counts.STAGES)
            self.assertEqual(zip_counts.stage_queries(state), queries)
            self.assertEqual(";\n".join(f"CREATE TEMP TABLE {view} AS\n{query}"
                                        for view, query in queries), script)

    def test_view_and_table_queries_keep_literals_and_newlines(self):
        for kind in ("VIEW", "TABLE"):
            for prefix in ("", "pilot_"):
                query = "SELECT 'quad_segs=8',\n       200.0 AS radius\n"
                script = f"CREATE TEMP {kind} {prefix}buffers AS\n{query};\n"
                def extract(selected_prefix):
                    return staged_sql.stage_queries(script, ("buffers",), prefix=selected_prefix)
                self.assertEqual(extract(prefix), (("buffers", query),))
                with self.assertRaises(ValueError):
                    extract("other_")
                self.assertEqual(extract(prefix), (("buffers", query),))

    def test_missing_reordered_duplicate_and_extra_stages_fail_then_restore(self):
        script = parcel.sql_asset("staged.sql", 0.02)
        names = tuple(f"parcel_{name}" for name in ("bounds", "study", *parcel.STAGES))
        for altered, declared in (
                (script, ()), (script, names[:-1]), (script, names + (names[-1],)),
                (script, tuple(reversed(names))),
                (script.replace("parcel_join AS", "parcel_other AS"), names),
                (script + ";\nSELECT 1", names), (script + "; trailing", names),
                (script.replace("SELECT ST_Envelope", "DELETE ST_Envelope", 1), names)):
            with self.subTest(declarations=declared, suffix=altered[-30:]):
                with self.assertRaises(ValueError):
                    staged_sql.stage_queries(altered, declared)
                self.assertEqual(len(staged_sql.stage_queries(script, names)), len(names))
        with self.assertRaises(ValueError):
            staged_sql.stage_queries("CREATE TEMP VIEW x AS\nSELECT ';';", ("x",))
