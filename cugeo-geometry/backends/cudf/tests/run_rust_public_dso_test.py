#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the required Rust/native public-DSO test."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from native.source_closure_identity import evidence_schema_identity, load_build_identity
from native.source_inventory import validate_manifest_schema

RECEIPT_SCHEMA = evidence_schema_identity(ROOT, (
    "backends/cudf/tests/run_rust_public_dso_test.py",
    "tools/native/source_closure_identity.py",
))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path, subject: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ValueError(f"{subject} is missing: {resolved}")
    return resolved


def file_identity(path: Path) -> list[int]:
    value = path.stat()
    return [
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    ]


def snapshot_file(path: Path, subject: str) -> dict:
    if not path.is_absolute() or path.is_symlink():
        raise ValueError(f"{subject} must be an absolute non-symlink path")
    resolved = require_file(path, subject)
    return {
        "path": str(resolved),
        "sha256": sha256(resolved),
        "file_identity": file_identity(resolved),
    }


def candidate_provenance(candidate_document: dict) -> tuple[str, dict]:
    """Snapshot the record a Phase-0 candidate manifest pins its libcudf by.

    Returns ``("candidate_source_manifest", snapshot)`` for a source-built
    candidate and ``("candidate_package_record", snapshot)`` for a prebuilt
    package. Raises ValueError when the manifest has neither record or the
    file's SHA-256 differs from the one the manifest records.
    """
    validate_manifest_schema(candidate_document, "phase0")
    records = candidate_document["sources_and_patches"]
    for field, key in (
        ("candidate", "candidate_source_manifest"),
        ("package_record", "candidate_package_record"),
    ):
        record = records.get(field)
        if record is None:
            continue
        subject = key.replace("_", " ")
        snapshot = snapshot_file(Path(record["path"]), subject)
        validate_manifest_schema(json.loads(Path(snapshot["path"]).read_bytes()),
                                 "source" if field == "candidate" else "package")
        if record.get("sha256") != snapshot["sha256"]:
            raise ValueError(f"{subject} digest differs")
        return key, snapshot
    raise ValueError("candidate manifest records neither a source manifest nor a package record")


def logic_registration_inputs(
    public_library: Path | None,
    expected_backend_digest: str | None,
    build_identity: Path | None,
) -> tuple[dict, dict, str]:
    if (
        public_library is None
        or expected_backend_digest is None
        or build_identity is None
    ):
        raise ValueError(
            "logic receipt requires explicit public-library, backend-digest, and build-identity arguments"
        )
    public = snapshot_file(public_library, "selected public DSO")
    build = snapshot_file(build_identity, "build identity")
    identity = load_build_identity(Path(build["path"]))
    digest = identity.get("build_identity_sha256")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        or expected_backend_digest != digest
    ):
        raise ValueError(
            "logic receipt build identity differs from explicit backend digest"
        )
    return public, build, digest


REQUIRE_CLEAN_SOURCE_ENVIRONMENT = "CUGEO_GEOMETRY_CUDF_REQUIRE_CLEAN_SOURCE"


def source_identity(root: Path, require_clean: bool = False) -> dict:
    """Record the source commit/tree and whether the worktree was clean.

    Ordinary test runs record a dirty worktree honestly (``clean: false``)
    instead of refusing it; a receipt consumer that needs a clean source
    admits only ``clean: true``.  Evidence mode (``--require-clean-source`` or
    ``CUGEO_GEOMETRY_CUDF_REQUIRE_CLEAN_SOURCE=1``) refuses a dirty worktree up front.
    """

    def git(*arguments: str) -> str:
        return subprocess.check_output(["git", *arguments], cwd=root, text=True).strip()

    dirty = git("status", "--porcelain=v1", "--untracked-files=all")
    if dirty and require_clean:
        raise ValueError("public-sentinel evidence source worktree is not clean")
    return {
        "source_commit": git("rev-parse", "HEAD"),
        "source_tree": git("rev-parse", "HEAD^{tree}"),
        "clean": not dirty,
    }


def _verify_source_identity(
    source: dict, root: Path, require_clean: bool, label: str
) -> None:
    current = source_identity(root, require_clean)
    if any(current[key] != source[key] for key in ("source_commit", "source_tree")):
        raise ValueError(f"{label} public-sentinel source identity changed during execution")
    if not current["clean"]:
        # A tree that becomes dirty mid-run can never yield a clean receipt.
        source["clean"] = False


def verify_logic_snapshot(
    files: dict[str, dict], source: dict, root: Path, require_clean: bool = False
) -> None:
    for subject, expected in files.items():
        actual = snapshot_file(Path(expected["path"]), subject.replace("_", " "))
        if actual != expected:
            raise ValueError(
                f"logic public-sentinel {subject} changed during execution"
            )
    _verify_source_identity(source, root, require_clean, "logic")


def verify_to_int64_snapshot(
    files: dict[str, dict], source: dict, root: Path, require_clean: bool = False
) -> None:
    for subject, expected in files.items():
        actual = snapshot_file(Path(expected["path"]), subject.replace("_", " "))
        if actual != expected:
            raise ValueError(
                f"ToInt64 public-sentinel {subject} changed during execution"
            )
    _verify_source_identity(source, root, require_clean, "ToInt64")


def selected_tests(args: argparse.Namespace) -> tuple[tuple[str, str | None], ...]:
    """The cargo tests of cugeo_geometry_cudf_native_parity that the selected mode runs, each with its
    CUGEO_GEOMETRY_CUDF_TEST_GROUPED_RESULT_FAILURE_STAGE value or None, in run order."""
    if args.flatgeobuf_only:
        return (("flatgeobuf_public::native_live_flatgeobuf_crs_binding", None),)
    elif args.to_int64_live_only:
        return (
            ("native_live_to_int64_cast_identity_extrema_reuse_and_zero_rows", None),
            ("native_live_to_int64_cuda_arrow_and_libcudf_survive_all_callers", None),
        )
    elif args.to_int64_sanitizer_success_only:
        return (("native_live_to_int64_cast_identity_extrema_reuse_and_zero_rows", None),)
    elif args.logic_live_only:
        return (
            ("native_live_boolean_logic_truth_tables_nested_reuse_and_zero_rows", None),
            (
                "native_live_boolean_logic_cuda_arrow_and_libcudf_survive_all_callers",
                None,
            ),
        )
    elif args.equality_live_only:
        return (
            ("native_live_equality_executes_cuda_host_and_zero_rows", None),
            (
                "native_live_equality_failures_roll_back_and_retry_same_context",
                None,
            ),
            (
                "native_live_equality_arrow_libcudf_survives_early_caller_result_context_release",
                None,
            ),
        )
    elif args.geometry_is_null_live_only:
        return (
            ("native_live_geometry_is_null_executes_reuses_and_exports", None),
            (
                "native_live_geometry_is_null_failure_rolls_back_and_same_context_retries",
                None,
            ),
            ("native_live_geometry_is_null_arrow_libcudf_lifetimes", None),
        )
    elif args.direct_projection_only:
        return (("native_live_direct_projection_executes_and_exports_host", None),)
    elif args.topology_matrix_only:
        return (
            (
                "native_live_grouped_spatial_count_executes_every_topology_orientation",
                None,
            ),
        )
    elif args.grouped_result_state_matrix_only:
        return tuple(
            (
                "native_live_grouped_spatial_count_result_state_failure_is_atomic",
                str(stage),
            )
            for stage in range(1, 8)
        )
    elif args.grouped_arrow_ownership_only:
        return (
            (
                "native_live_grouped_spatial_count_arrow_device_survives_result_release",
                None,
            ),
            (
                "native_live_grouped_spatial_count_arrow_roots_retire_before_result",
                None,
            ),
        )
    elif args.grouped_arrow_early_context_only:
        return (
            (
                "native_live_grouped_spatial_count_arrow_device_survives_caller_context_release",
                None,
            ),
        )
    elif args.live_execution_only:
        return (
            ("native_live_transform_preparation_preserves_structural_priority", None),
            ("native_live_literal_projection_materializes_and_exports_host", None),
            ("native_live_literal_projection_zero_rows_exports_empty_columns", None),
            (
                "native_live_literal_projection_restores_foreign_current_context",
                None,
            ),
            ("native_live_direct_projection_executes_and_exports_host", None),
            ("native_live_grouped_spatial_count_executes_and_exports_host", None),
            ("native_live_grouped_spatial_count_reports_memory_envelope", None),
            ("native_live_grouped_spatial_count_leaves_prior_current_resource", None),
            (
                "native_live_grouped_spatial_count_empty_match_stream_exports_host",
                None,
            ),
            (
                "native_live_grouped_spatial_count_explores_geometry_and_group_keys",
                None,
            ),
            (
                "native_live_grouped_spatial_count_executes_every_topology_orientation",
                None,
            ),
            *(
                (
                    "native_live_grouped_spatial_count_result_state_failure_is_atomic",
                    str(stage),
                )
                for stage in range(1, 8)
            ),
            (
                "native_live_grouped_spatial_count_relational_exhaustion_rolls_back_and_retries",
                None,
            ),
            (
                "native_live_grouped_spatial_count_spatial_exhaustion_rolls_back_and_retries",
                None,
            ),
            (
                "native_live_grouped_spatial_count_export_exhaustion_preserves_result_and_retries",
                None,
            ),
            (
                "native_live_grouped_spatial_count_retained_alias_survives_original_release",
                None,
            ),
            (
                "native_live_grouped_spatial_count_cuda_lease_survives_result_release",
                None,
            ),
            (
                "native_live_grouped_spatial_count_arrow_device_survives_result_release",
                None,
            ),
            (
                "native_live_grouped_spatial_count_arrow_roots_retire_before_result",
                None,
            ),
            (
                "native_live_grouped_spatial_count_arrow_device_survives_caller_context_release",
                None,
            ),
        )
    else:
        return (
            ("rust_and_native_table_preflight_are_exactly_aligned", None),
            ("native_public_authority_boundaries_precede_cuda", None),
            ("spatialbench_queries_plan_stage_programs", None),
            ("native_zero_export_budget_does_not_gate_a_query_that_needs_none", None),
            ("rust_and_native_read_record_mutations_are_exactly_aligned", None),
            ("rust_and_native_program_admission_are_exactly_aligned", None),
            ("catalog_cross_operation_contracts_reject_before_authority_projection", None),
            ("native_live_equality_profiles_all_three_types_execution_range", None),
            ("native_live_grouped_spatial_count_terminal_failure_cancels_and_retries", None),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--test-support", type=Path, required=True)
    parser.add_argument("--build-identity", type=Path)
    parser.add_argument("--candidate-manifest", type=Path)
    parser.add_argument("--logic-receipt", type=Path)
    parser.add_argument("--to-int64-receipt", type=Path)
    parser.add_argument("--public-library", type=Path)
    parser.add_argument("--expected-backend-digest")
    parser.add_argument(
        "--require-clean-source",
        action="store_true",
        help=(
            "evidence mode: refuse a dirty worktree instead of recording "
            f"clean=false (also enabled by {REQUIRE_CLEAN_SOURCE_ENVIRONMENT}=1)"
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--flatgeobuf-only", action="store_true",
                      help="run only the real public-DSO FlatGeobuf CRS binding test")
    mode.add_argument(
        "--live-execution-only",
        action="store_true",
        help="run only the real-GPU public execution gates",
    )
    mode.add_argument(
        "--direct-projection-only",
        help=(
            "run only the direct-projection lifetime test, which alone reads the "
            "CUGEO_GEOMETRY_CUDF_TEST_{RELEASE,HOST,RESULT,ARROW_RETIREMENT}_* failure modes"
        ),
        action="store_true",
    )
    mode.add_argument(
        "--topology-matrix-only",
        action="store_true",
        help="run only the real-GPU grouped topology/orientation matrix",
    )
    mode.add_argument(
        "--grouped-result-state-matrix-only",
        action="store_true",
        help="run only the seven real-GPU grouped owned-result failure stages",
    )
    mode.add_argument(
        "--grouped-arrow-ownership-only",
        action="store_true",
        help="run only the two real-GPU grouped Arrow/libcudf ownership orders",
    )
    mode.add_argument(
        "--grouped-arrow-early-context-only",
        action="store_true",
        help="run only the real-GPU grouped Arrow early-caller-context order",
    )
    mode.add_argument(
        "--geometry-is-null-live-only",
        action="store_true",
        help="run only the public geometry IsNull correctness/lifetime matrix",
    )
    mode.add_argument(
        "--equality-live-only",
        action="store_true",
        help="run only the bounded public primitive equality correctness/lifetime matrix",
    )
    mode.add_argument(
        "--logic-live-only",
        action="store_true",
        help="run only the public nested Boolean DAG correctness/lifetime matrix",
    )
    mode.add_argument(
        "--to-int64-live-only",
        action="store_true",
        help="run only the canonical public ToInt64 correctness/lifetime gates",
    )
    mode.add_argument(
        "--to-int64-sanitizer-success-only",
        action="store_true",
        help="run only the canonical ToInt64 success gate under an external sanitizer",
    )
    parser.add_argument(
        "--list-selectors",
        action="store_true",
        help="print the tests this command line runs, one per line, and run nothing",
    )
    args = parser.parse_args()
    if args.list_selectors:
        for test in dict.fromkeys(test for test, _ in selected_tests(args)):
            print(test)
        return

    root = args.root.resolve()
    require_clean = (
        args.require_clean_source
        or os.environ.get(REQUIRE_CLEAN_SOURCE_ENVIRONMENT) == "1"
    )
    if not (root / "Cargo.toml").is_file():
        raise ValueError(f"workspace root has no Cargo.toml: {root}")
    if args.logic_live_only:
        for path, subject in (
            (args.test_support, "test-support DSO"),
            (args.build_identity, "build identity"),
            (args.candidate_manifest, "candidate manifest"),
            (args.public_library, "public library"),
        ):
            if path is None or not path.is_absolute() or path.is_symlink():
                raise ValueError(
                    f"logic {subject} must be an absolute non-symlink path"
                )
    if args.to_int64_live_only:
        for path, subject in (
            (args.test_support, "test-support DSO"),
            (args.build_identity, "build identity"),
            (args.candidate_manifest, "candidate manifest"),
            (args.public_library, "public library"),
        ):
            if path is None or not path.is_absolute() or path.is_symlink():
                raise ValueError(f"ToInt64 {subject} must be an absolute non-symlink path")
    test_support = require_file(args.test_support, "test-support DSO")
    if args.to_int64_receipt is None and (
        len(
            {
                args.logic_receipt is None,
                args.build_identity is None,
                args.candidate_manifest is None,
                args.public_library is None,
                args.expected_backend_digest is None,
            }
        )
        != 1
    ):
        raise ValueError(
            "logic receipt and all explicit artifact identity arguments must be supplied together"
        )
    if args.logic_receipt is not None and not args.logic_live_only:
        raise ValueError(
            "logic receipt is valid only for the exact logic live selector"
        )
    to_int64_artifacts = (
        args.build_identity,
        args.candidate_manifest,
        args.public_library,
        args.expected_backend_digest,
    )
    if args.to_int64_receipt is not None:
        if not args.to_int64_live_only:
            raise ValueError("ToInt64 receipt is valid only for the exact ToInt64 live selector")
        if any(value is None for value in to_int64_artifacts):
            raise ValueError("ToInt64 receipt requires all explicit artifact identity arguments")
    elif args.to_int64_live_only and any(value is not None for value in to_int64_artifacts):
        raise ValueError("ToInt64 artifact identity arguments require a receipt")
    build_identity = (
        require_file(args.build_identity, "cugeo-geometry-cudf build identity")
        if args.build_identity is not None
        else None
    )
    candidate_manifest = (
        require_file(args.candidate_manifest, "cugeo-geometry-cudf candidate manifest")
        if args.candidate_manifest is not None
        else None
    )
    cargo = shutil.which("cargo")
    if cargo is None:
        raise ValueError("cargo is required for the Rust public-DSO test")

    environment = os.environ.copy()
    environment["CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO"] = str(test_support)
    if not environment.get("BINDGEN_EXTRA_CLANG_ARGS"):
        include = subprocess.check_output(
            ["cc", "-print-file-name=include"], text=True
        ).strip()
        environment["BINDGEN_EXTRA_CLANG_ARGS"] = f"-isystem {include}"

    if args.geometry_is_null_live_only:
        # The ordinary CTest gate always covers both exact geometry families.
        # Profiling supplies this selector while invoking the exact Rust test
        # directly, so a caller's ambient setting must not narrow this matrix.
        environment.pop("CUGEO_GEOMETRY_CUDF_GEOMETRY_IS_NULL_PROFILE_FAMILY", None)
    tests = selected_tests(args)
    logic_terminals = []
    terminal_directory = None
    logic_files = None
    logic_source = None
    logic_environment = None
    to_int64_terminals = []
    to_int64_files = None
    to_int64_source = None
    to_int64_environment = None
    if args.logic_receipt is not None:
        assert build_identity is not None and candidate_manifest is not None
        receipt_path = args.logic_receipt.resolve()
        if args.logic_receipt.is_symlink():
            raise ValueError("logic receipt path must not be a symlink")
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        # Invalidate any earlier success before starting this exact run. A
        # failing subprocess must never leave a reusable successful receipt.
        receipt_path.unlink(missing_ok=True)
        terminal_directory = receipt_path.parent / f"{receipt_path.stem}-terminals"
        if terminal_directory.is_symlink():
            raise ValueError("logic terminal directory must not be a symlink")
        terminal_directory.mkdir(parents=True, exist_ok=True)
        public_snapshot, build_snapshot, digest = logic_registration_inputs(
            args.public_library,
            args.expected_backend_digest,
            build_identity,
        )
        logic_files = {
            "public_library": public_snapshot,
            "test_support_library": snapshot_file(test_support, "test-support DSO"),
            "build_identity": build_snapshot,
            "candidate_manifest": snapshot_file(
                candidate_manifest, "candidate manifest"
            ),
        }
        logic_provenance, provenance_snapshot = candidate_provenance(
            json.loads(candidate_manifest.read_text())
        )
        logic_files[logic_provenance] = provenance_snapshot
        logic_source = source_identity(root, require_clean)
        logic_environment = {
            "CUGEO_GEOMETRY_CUDF_LIBRARY": logic_files["public_library"]["path"],
            "CUGEO_GEOMETRY_CUDF_EXPECTED_LIBRARY_SHA256": logic_files["public_library"][
                "sha256"
            ],
            "CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST": digest,
            "CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO": logic_files["test_support_library"][
                "path"
            ],
            "CUGEO_GEOMETRY_CUDF_EXPECTED_TEST_SUPPORT_SHA256": logic_files[
                "test_support_library"
            ]["sha256"],
        }
        environment.update(logic_environment)
        verify_logic_snapshot(logic_files, logic_source, root, require_clean)
    if args.to_int64_receipt is not None:
        assert build_identity is not None and candidate_manifest is not None
        to_int64_receipt_path = args.to_int64_receipt.resolve()
        if args.to_int64_receipt.is_symlink():
            raise ValueError("ToInt64 receipt path must not be a symlink")
        to_int64_receipt_path.parent.mkdir(parents=True, exist_ok=True)
        to_int64_receipt_path.unlink(missing_ok=True)
        terminal_directory = to_int64_receipt_path.parent / f"{to_int64_receipt_path.stem}-terminals"
        if terminal_directory.is_symlink():
            raise ValueError("ToInt64 terminal directory must not be a symlink")
        terminal_directory.mkdir(parents=True, exist_ok=True)
        public_snapshot, build_snapshot, digest = logic_registration_inputs(
            args.public_library, args.expected_backend_digest, build_identity
        )
        to_int64_files = {
            "public_library": public_snapshot,
            "test_support_library": snapshot_file(test_support, "test-support DSO"),
            "build_identity": build_snapshot,
            "candidate_manifest": snapshot_file(candidate_manifest, "candidate manifest"),
        }
        to_int64_provenance, provenance_snapshot = candidate_provenance(
            json.loads(candidate_manifest.read_text())
        )
        to_int64_files[to_int64_provenance] = provenance_snapshot
        to_int64_source = source_identity(root, require_clean)
        to_int64_environment = {
            "CUGEO_GEOMETRY_CUDF_LIBRARY": to_int64_files["public_library"]["path"],
            "CUGEO_GEOMETRY_CUDF_EXPECTED_LIBRARY_SHA256": to_int64_files["public_library"]["sha256"],
            "CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST": digest,
            "CUGEO_GEOMETRY_CUDF_TEST_SUPPORT_DSO": to_int64_files["test_support_library"]["path"],
            "CUGEO_GEOMETRY_CUDF_EXPECTED_TEST_SUPPORT_SHA256": to_int64_files["test_support_library"]["sha256"],
        }
        environment.update(to_int64_environment)
        verify_to_int64_snapshot(to_int64_files, to_int64_source, root, require_clean)
    for test, grouped_result_failure_stage in tests:
        test_environment = environment.copy()
        if grouped_result_failure_stage is not None:
            test_environment["CUGEO_GEOMETRY_CUDF_TEST_GROUPED_RESULT_FAILURE_STAGE"] = (
                grouped_result_failure_stage
            )
        else:
            test_environment.pop("CUGEO_GEOMETRY_CUDF_TEST_GROUPED_RESULT_FAILURE_STAGE", None)
        command = [
            cargo,
            "test",
            "-p",
            "cugeo-geometry-execution",
            "--test",
            "cugeo_geometry_cudf_native_parity",
            # Several selected tests are cfg(feature = "cudf-request");
            # without it they compile out and the selector runs nothing.
            "--features",
            "cudf-request",
        ]
        command.extend(
            [
                test,
                "--",
                "--exact",
                "--include-ignored",
                "--nocapture",
            ]
        )
        completed = subprocess.run(
            command,
            cwd=root,
            env=test_environment,
            check=False,
            capture_output=True,
            text=True,
        )
        if logic_files is not None and logic_source is not None:
            verify_logic_snapshot(logic_files, logic_source, root, require_clean)
        if to_int64_files is not None and to_int64_source is not None:
            verify_to_int64_snapshot(to_int64_files, to_int64_source, root, require_clean)
        print(completed.stdout, end="")
        print(completed.stderr, end="", file=sys.stderr)
        completed.check_returncode()
        passed = [
            int(count)
            for count in re.findall(r"^test result: ok\. (\d+) passed", completed.stdout, re.M)
        ]
        if sum(passed) != 1:
            raise ValueError(f"selector {test} ran {sum(passed)} tests, expected exactly 1")
        if args.logic_receipt is not None:
            assert terminal_directory is not None
            stdout = terminal_directory / f"{test}.stdout.log"
            stderr = terminal_directory / f"{test}.stderr.log"
            stdout.write_text(completed.stdout)
            stderr.write_text(completed.stderr)
            logic_terminals.append(
                {
                    "test": test,
                    "command": command,
                    "environment": logic_environment,
                    "returncode": completed.returncode,
                    "stdout": {
                        "path": str(stdout.resolve()),
                        "sha256": sha256(stdout),
                    },
                    "stderr": {
                        "path": str(stderr.resolve()),
                        "sha256": sha256(stderr),
                    },
                }
            )
        if args.to_int64_receipt is not None:
            assert terminal_directory is not None
            stdout = terminal_directory / f"{test}.stdout.log"
            stderr = terminal_directory / f"{test}.stderr.log"
            stdout.write_text(completed.stdout)
            stderr.write_text(completed.stderr)
            to_int64_terminals.append({
                "test": test,
                "command": command,
                "environment": to_int64_environment,
                "returncode": completed.returncode,
                "stdout": {"path": str(stdout.resolve()), "sha256": sha256(stdout)},
                "stderr": {"path": str(stderr.resolve()), "sha256": sha256(stderr)},
            })

    if args.logic_receipt is not None:
        assert logic_files is not None and logic_source is not None
        verify_logic_snapshot(logic_files, logic_source, root, require_clean)
        digest = logic_environment["CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST"]
        receipt = {
            "schema": RECEIPT_SCHEMA,
            "scenario": "logic-public-current-resource-sentinel",
            "selector": "--logic-live-only",
            **logic_source,
            "public_library": {
                **logic_files["public_library"],
                "build_identity_sha256": digest,
            },
            "test_support_library": logic_files["test_support_library"],
            "build_identity": {
                **logic_files["build_identity"],
                "build_identity_sha256": digest,
            },
            "candidate_manifest": logic_files["candidate_manifest"],
            logic_provenance: logic_files[logic_provenance],
            "registration": {
                "public_library_argument": logic_files["public_library"]["path"],
                "expected_backend_digest_argument": digest,
            },
            "tests": logic_terminals,
        }
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")

    if args.to_int64_receipt is not None:
        assert to_int64_files is not None and to_int64_source is not None
        verify_to_int64_snapshot(to_int64_files, to_int64_source, root, require_clean)
        digest = to_int64_environment["CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST"]
        receipt = {
            "schema": RECEIPT_SCHEMA,
            "scenario": "to-int64-public-resource-lifetime-sentinel",
            "selector": "--to-int64-live-only",
            **to_int64_source,
            "public_library": {**to_int64_files["public_library"], "build_identity_sha256": digest},
            "test_support_library": to_int64_files["test_support_library"],
            "build_identity": {**to_int64_files["build_identity"], "build_identity_sha256": digest},
            "candidate_manifest": to_int64_files["candidate_manifest"],
            to_int64_provenance: to_int64_files[to_int64_provenance],
            "registration": {
                "public_library_argument": to_int64_files["public_library"]["path"],
                "expected_backend_digest_argument": digest,
            },
            "tests": to_int64_terminals,
        }
        to_int64_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
