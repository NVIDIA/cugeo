# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rule tests for tools/adapter_layers.py over copied and synthetic adapter roots.

Owns: the checker's failure modes (layers, imports, budgets, coverage, shared
roots, Rust in an adapter root, layer-table selection) on the cugeo-geometry-velox and
cudf-interop roots and on a synthetic C++ adapter root.
Does not own: building or running any adapter.
"""
import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import adapter_layers as checker

VELOX = ROOT / "backends" / "velox"
INTEROP = ROOT / "backends" / "cudf-interop"
SHARED_METADATA = ROOT / "common" / "metadata"


def check(root, manifest=None):
    return checker.check(root, checker.load(root, manifest))


class VeloxAdapterLayersTests(unittest.TestCase):
    def tree(self):
        """A copy of the Velox root and its shared root in the repository layout."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name) / "backends" / "velox"
        table = checker.load(VELOX)
        for name in ["adapter-layers.toml", *table["files"]]:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(VELOX / name, target)
        shutil.copytree(SHARED_METADATA, Path(directory.name) / "common" / "metadata")
        return root

    def add(self, root, name, content):
        with (root / name).open("a") as handle:
            handle.write("\n" + content + "\n")

    def failure(self, root, expected):
        report = check(root)
        self.assertFalse(report.ok)
        self.assertTrue(any(expected in line for line in report.failures), report.lines())

    def test_current_tree(self):
        report = check(VELOX)
        self.assertTrue(report.ok, report.lines())

    def test_size_inventory_counts_production_examples_and_patch_surface(self):
        root = self.tree()
        before = checker.size_report(root, checker.load(root))
        self.add(root, "src/exec/join_probe.cpp", "// additional line")
        self.add(root, "examples/engine_resource_contract.cpp", "// fixture line")
        (root / "patches").mkdir()
        (root / "patches" / "example.patch").write_text(
            "--- a/file.cpp\n+++ b/file.cpp\n@@ -1 +1,2 @@\n-old\n+new\n+extra\n")
        after = checker.size_report(root, checker.load(root))
        self.assertEqual(after["production_lines"], before["production_lines"] + 2)
        self.assertEqual(after["example_test_lines"], before["example_test_lines"] + 2)
        self.assertEqual(after["operation_driver_lines"]["join"], before["operation_driver_lines"]["join"] + 2)
        patch = after["upstream_patches"]["example.patch"]
        self.assertEqual((patch["added_lines"], patch["removed_lines"], patch["files"]), (2, 1, ["file.cpp"]))

    def shared(self, root):
        return root.parents[1] / "common" / "metadata"

    def test_shared_metadata_cannot_import_an_engine(self):
        root = self.tree()
        self.add(self.shared(root), "src/geoparquet.cpp", "#include <cudf/io/parquet.hpp>")
        self.failure(root, "engine/device dependency in shared host component")

    def test_shared_metadata_cannot_import_the_adapter(self):
        root = self.tree()
        self.add(self.shared(root), "src/geoparquet.cpp", "#include <cugeo/geometry/velox/runtime/resource.h>")
        self.failure(root, "engine/device dependency in shared host component")

    def test_shared_metadata_obeys_source_budget(self):
        root = self.tree()
        self.add(self.shared(root), "src/geoparquet.cpp", "\n" * 1501)
        self.failure(root, "1500-line budget")

    def test_shared_metadata_cannot_escape_its_component(self):
        root = self.tree()
        self.add(self.shared(root), "src/geoparquet.cpp", '#include "../../../backend_private.h"')
        self.failure(root, "escapes its component")

    def test_declared_shared_root_must_exist(self):
        root = self.tree()
        shutil.rmtree(self.shared(root))
        self.failure(root, "declared shared root is missing")

    def test_installed_public_arrow_abi_is_allowed(self):
        root = self.tree()
        self.add(root, "src/interop/function_values.cpp", "#include <cugeo/geometry/cuda/arrow_c_device.h>")
        report = check(root)
        self.assertTrue(report.ok, report.lines())

    def test_registration_can_import_runtime_resource(self):
        root = self.tree()
        self.add(root, "src/registration/registration.cpp",
                 "#include <cugeo/geometry/velox/runtime/resource.h>")
        self.assertTrue(check(root).ok)

    def test_lower_module_cannot_import_registration(self):
        root = self.tree()
        self.add(root, "include/cugeo/geometry/velox/contracts/passthrough.h",
                 "#include <cugeo/geometry/velox/registration/registration.h>")
        self.failure(root, "higher-layer")

    def test_production_allocations_cannot_bypass_engine_resource(self):
        root = self.tree()
        self.add(root, "src/exec/join_probe.cpp", "auto resource = cudf::get_current_device_resource_ref();")
        self.failure(root, "process-default allocation bypasses the engine resource")

    def test_standalone_fixture_can_use_process_resource(self):
        root = self.tree()
        self.add(root, "examples/engine_resource_contract.cpp", "auto resource = cudf::get_current_device_resource_ref();")
        self.assertTrue(check(root).ok)

    def test_private_sdk_and_mutable_checkout_headers(self):
        for include in ["cugeo/geometry/cuda/private.h", "../../cuda/src/private.hpp",
                        "../../cudf/src/stage_plan.h", "../../../rmm/include/rmm/foo.hpp",
                        "geos_c.h"]:
            with self.subTest(include=include):
                root = self.tree()
                self.add(root, "src/exec/passthrough.cpp", f"#include <{include}>")
                self.assertFalse(check(root).ok)

    def test_unlisted_include_fragment_cannot_hide_sources(self):
        root = self.tree()
        (root / "src/hidden.inc").write_text("// code\n")
        self.failure(root, "handwritten source has no adapter layer")

    def test_cross_operation_import(self):
        root = self.tree()
        target = root / "include/cugeo/geometry/velox/exec/other.h"
        target.write_text("// Another operation.\n")
        self.add(root, "adapter-layers.toml", '"include/cugeo/geometry/velox/exec/other.h" = "O:other"')
        self.add(root, "src/exec/passthrough.cpp", "#include <cugeo/geometry/velox/exec/other.h>")
        self.failure(root, "another operation")

    def test_plain_contracts_cannot_depend_on_engine_vectors(self):
        root = self.tree()
        self.add(root, "include/cugeo/geometry/velox/contracts/passthrough.h", "#include <velox/vector/ComplexVector.h>")
        self.failure(root, "engine/device dependency")


class InteropLayersTests(unittest.TestCase):
    """The cudf-interop root: no engine, frontend, other backend or Rust bridge."""

    def tree(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name) / "backends" / "cudf-interop"
        table = checker.load(INTEROP)
        for name in ["interop-layers.toml", *table["files"]]:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(INTEROP / name, target)
        return root

    def add(self, root, name, content):
        with (root / name).open("a") as handle:
            handle.write("\n" + content + "\n")

    def failure(self, root, expected):
        report = check(root)
        self.assertFalse(report.ok)
        self.assertTrue(any(expected in line for line in report.failures), report.lines())

    def test_current_tree(self):
        report = check(INTEROP)
        self.assertTrue(report.ok, report.lines())

    def test_default_table_is_the_interop_table(self):
        self.assertEqual(checker.manifest_path(INTEROP).name, "interop-layers.toml")
        self.assertEqual(checker.manifest_path(VELOX).name, "adapter-layers.toml")

    def test_two_tables_in_one_root_are_ambiguous(self):
        root = self.tree()
        shutil.copyfile(root / "interop-layers.toml", root / "adapter-layers.toml")
        with self.assertRaises(ValueError):
            checker.load(root)

    def test_engines_frontends_and_backends_are_forbidden(self):
        for include in ["velox/exec/Operator.h", "duckdb.hpp", "sirius/operator.hpp",
                        "cugeo/geometry/velox/errors/errors.h", "cugeo/geometry/fragment.h",
                        "cugeo/geometry/function.h", "cugeo/geometry/./fragment.h",
                        "cugeo/geometry/cuda/../function.h", r"cugeo\geometry\fragment.h",
                        r"cugeo\geometry\function.h",
                        "cugeo/geometry/metadata/geoarrow.h", "cugeo/raster/raster.h",
                        "cugeo/geometry/cudf/api.h", "cugeo/geometry/cuda/src/device/x.cuh", "geos_c.h"]:
            with self.subTest(include=include):
                root = self.tree()
                self.add(root, "src/interop/wkb.cpp", f"#include <{include}>")
                self.failure(root, "forbidden")

    def test_contracts_stay_engine_free(self):
        for include in ["cudf/types.hpp", "rmm/resource_ref.hpp", "cuda/stream_ref", "cuda_runtime_api.h"]:
            with self.subTest(include=include):
                root = self.tree()
                self.add(root, "include/cugeo/geometry/cudf_interop/contracts/columns.hpp", f"#include <{include}>")
                self.failure(root, "engine/device dependency in an engine-free layer")

    def test_runtime_cannot_import_interop(self):
        root = self.tree()
        self.add(root, "src/runtime/session.cpp", "#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>")
        self.failure(root, "outside its module contract")

    def test_production_allocations_take_the_callers_resource(self):
        root = self.tree()
        self.add(root, "src/interop/pairs.cpp", "auto resource = cudf::get_current_device_resource_ref();")
        self.failure(root, "process-default allocation bypasses the engine resource")


TOY_TABLE = """
[budget]
warn_lines = 80
fail_lines = 120
driver_target_lines = 40

[[layer]]
id = "C"
name = "contracts"
[[layer]]
id = "R"
name = "runtime"
[[layer]]
id = "I"
name = "interop"
[[layer]]
id = "T"
name = "tests"

[includes]
public_prefixes = ["cugeo/toy/"]
forbidden_prefixes = ["cugeo/geometry/cuda/src/"]

[rules]
engine_free_layers = ["C"]
engine_free_prefixes = ["toyengine/", "cudf/"]
process_resource_layers = ["T"]

[coverage]
patterns = ["include/**/*.h", "src/**/*.cpp", "tests/**/*.cpp"]
importers_of_layers = ["C", "R", "I"]

[dependencies]
C = ["C"]
R = ["C", "R"]
I = ["C", "R", "I"]
T = ["C", "R", "I", "T"]

[files]
"include/cugeo/toy/contracts/span.h" = "C"
"include/cugeo/toy/runtime/stream.h" = "R"
"src/runtime/stream.cpp" = "R"
"include/cugeo/toy/interop/column.h" = "I"
"src/interop/column.cpp" = "I"
"tests/column_test.cpp" = "T"
"""

TOY_SOURCES = {
    "include/cugeo/toy/contracts/span.h": "#pragma once\n#include <cstdint>\n",
    "include/cugeo/toy/runtime/stream.h": "#pragma once\n#include <cugeo/toy/contracts/span.h>\n",
    "src/runtime/stream.cpp": "#include <cugeo/toy/runtime/stream.h>\n",
    "include/cugeo/toy/interop/column.h":
        "#pragma once\n#include <cudf/column/column.hpp>\n#include <cugeo/toy/runtime/stream.h>\n",
    "src/interop/column.cpp": "#include <cugeo/toy/interop/column.h>\n#include <cugeo/geometry/cuda/api.h>\n",
    "tests/column_test.cpp":
        "#include <cugeo/toy/interop/column.h>\nauto r = cudf::get_current_device_resource_ref();\n",
}


class SecondAdapterRootTests(unittest.TestCase):
    """A synthetic adapter with its own namespace, layers, prefixes and table name."""

    def tree(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name) / "backends" / "toy-interop"
        for name, text in {"toy-layers.toml": TOY_TABLE, **TOY_SOURCES}.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        return root

    def check(self, root):
        return check(root, root / "toy-layers.toml")

    def add(self, root, name, content):
        with (root / name).open("a") as handle:
            handle.write(content + "\n")

    def failure(self, root, expected):
        report = self.check(root)
        self.assertFalse(report.ok)
        self.assertTrue(any(expected in line for line in report.failures), report.lines())

    def test_clean_root_passes(self):
        report = self.check(self.tree())
        self.assertTrue(report.ok, report.lines())

    def test_command_line_takes_root_and_manifest(self):
        root = self.tree()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            passed = checker.main(["--root", str(root), "--manifest", str(root / "toy-layers.toml")])
            self.add(root, "src/runtime/stream.cpp", "#include <cugeo/toy/interop/column.h>")
            failed = checker.main(["--root", str(root), "--manifest", str(root / "toy-layers.toml")])
        self.assertEqual((passed, failed), (0, 1), output.getvalue())
        self.assertIn(f"adapter layers {root}: FAIL", output.getvalue())

    def test_lower_layer_cannot_import_higher(self):
        root = self.tree()
        self.add(root, "src/runtime/stream.cpp", "#include <cugeo/toy/interop/column.h>")
        self.failure(root, "outside its module contract")

    def test_engine_free_layer_uses_its_root_prefixes(self):
        root = self.tree()
        self.add(root, "include/cugeo/toy/contracts/span.h", "#include <toyengine/vector.h>")
        self.failure(root, "engine/device dependency in an engine-free layer: toyengine/vector.h")

    def test_engine_free_prefixes_of_another_adapter_do_not_apply(self):
        root = self.tree()
        self.add(root, "include/cugeo/toy/contracts/span.h", "#include <velox/vector/ComplexVector.h>")
        report = self.check(root)
        self.assertTrue(report.ok, report.lines())

    def test_process_resource_only_in_declared_layers(self):
        root = self.tree()
        self.add(root, "src/interop/column.cpp", "auto r = cudf::get_current_device_resource_ref();")
        self.failure(root, "src/interop/column.cpp: process-default allocation")

    def test_unlisted_source_in_covered_directory(self):
        root = self.tree()
        (root / "tests" / "extra.inc").write_text("// code\n")
        self.failure(root, "tests/extra.inc: handwritten source has no adapter layer")

    def test_wildcard_led_pattern_scans_the_root(self):
        root = self.tree()
        table = root / "toy-layers.toml"
        table.write_text(table.read_text().replace(
            '"src/**/*.cpp"', '"**/*.cpp"'))
        (root / "src/hidden.inc").write_text("auto r = cudf::get_current_device_resource_ref();\n")
        self.add(root, "src/interop/column.cpp", '#include "../hidden.inc"')
        self.failure(root, "src/hidden.inc: handwritten source has no adapter layer")

    def test_unresolved_namespace_include(self):
        root = self.tree()
        self.add(root, "src/interop/column.cpp", "#include <cugeo/toy/interop/missing.h>")
        self.failure(root, "unresolved adapter include")

    def generate(self, root, name, layer):
        with (root / "toy-layers.toml").open("a") as handle:
            handle.write(f'\n[generated]\n"{name}" = "{layer}"\n')

    def test_a_generated_header_resolves_an_include_of_its_layer(self):
        root = self.tree()
        self.generate(root, "include/cugeo/toy/contracts/codes.h", "C")
        self.add(root, "src/runtime/stream.cpp", "#include <cugeo/toy/contracts/codes.h>")
        report = self.check(root)
        self.assertTrue(report.ok, report.lines())

    def test_a_generated_header_keeps_its_layer(self):
        root = self.tree()
        self.generate(root, "include/cugeo/toy/interop/codes.h", "I")
        self.add(root, "src/runtime/stream.cpp", "#include <cugeo/toy/interop/codes.h>")
        self.failure(root, "src/runtime/stream.cpp: dependency on include/cugeo/toy/interop/codes.h outside its "
                           "module contract")

    def test_a_generated_header_in_the_tree_or_the_files_table_fails(self):
        root = self.tree()
        self.generate(root, "include/cugeo/toy/contracts/codes.h", "C")
        (root / "include/cugeo/toy/contracts/codes.h").write_text("// stale copy\n")
        self.failure(root, "include/cugeo/toy/contracts/codes.h: a generated header is checked in")
        root = self.tree()
        self.generate(root, "include/cugeo/toy/contracts/span.h", "C")
        self.failure(root, "include/cugeo/toy/contracts/span.h: both a source file and a generated header")

    def test_private_sdk_header(self):
        root = self.tree()
        self.add(root, "src/interop/column.cpp", "#include <cugeo/geometry/cuda/detail/private.hpp>")
        self.failure(root, "non-public SDK header")

    def test_root_budget(self):
        root = self.tree()
        self.add(root, "src/interop/column.cpp", "\n" * 121)
        self.failure(root, "> 120")

    def test_rust_crate_or_source_in_the_root(self):
        for name in ["Cargo.toml", "planner/Cargo.toml", "src/planner/lib.rs"]:
            root = self.tree()
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text("")
            self.failure(root, f"{name}: Rust in an adapter root")

    def test_rust_under_target_or_hidden_directories_is_ignored(self):
        root = self.tree()
        for name in ["target/debug/build/x/out/lib.rs", ".cache/Cargo.toml"]:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text("")
        report = self.check(root)
        self.assertTrue(report.ok, report.lines())

    def test_listed_file_missing(self):
        root = self.tree()
        (root / "src/runtime/stream.cpp").unlink()
        self.failure(root, "src/runtime/stream.cpp: adapter manifest entry is missing")

    def test_size_report_uses_declared_test_layers(self):
        root = self.tree()
        report = checker.size_report(root, checker.load(root, root / "toy-layers.toml"))
        self.assertEqual(report["example_test_lines"], 2)
        self.assertEqual(report["production_lines"], 2 + 2 + 1 + 3 + 2)
        self.assertEqual((report["shared_lines"], report["upstream_patches"]), ({}, {}))


if __name__ == "__main__":
    unittest.main()
