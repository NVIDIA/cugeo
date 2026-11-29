#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the bounded cuDF 26.12 nullable-Boolean resource patch.

    validate_logic_resource_patch.py --checkout <cudf> --commit <sha> --prerequisite-patch <patch>
        --patch <patch> [--compiled-object <object>]

Reads the files both patches touch at <commit> from the cuDF git checkout through
pinned_cudf.py, never its HEAD or work tree, and applies, mutates and reverses the
patches on temporary copies of them. Fails with a reason when the commit is not in the
checkout, a patch does not apply, or a post-image or reverse check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pinned_cudf import PinnedSourceError, materialize, read_bytes, require_commit  # noqa: E402

PREREQUISITE_SHA256 = "deb2a6bae2ba57b06d7eb10679afcfffcc011be965225af522280f4b2b6cf542"
PATCHED_FILES = {
    "cpp/include/cudf/detail/binaryop.hpp",
    "cpp/src/binaryop/compiled/binary_ops.cu",
}
PREREQUISITE_FILES = {
    "cpp/include/cudf/detail/null_mask.cuh",
    "cpp/include/cudf/detail/null_mask.hpp",
    "cpp/src/binaryop/binaryop.cpp",
    "cpp/src/binaryop/compiled/binary_ops.cu",
    "cpp/src/binaryop/compiled/binary_ops.hpp",
    "cpp/src/binaryop/compiled/equality_ops.cu",
    "cpp/src/bitmask/null_mask.cu",
}
COPY_FILES = PATCHED_FILES | PREREQUISITE_FILES
SOURCE_FILES = COPY_FILES | {"VERSION"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def changed_files(patch_text: str) -> set[str]:
    return set(re.findall(r"^\+\+\+ b/(.+)$", patch_text, flags=re.MULTILINE))


def run_patch(root: Path, patch: Path, *options: str) -> None:
    subprocess.run(
        ["patch", "--batch", *options, "-p1", "-i", str(patch)],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )


def copy_source(source: Path) -> Path:
    temporary = Path(tempfile.mkdtemp(prefix="cugeo-geometry-cudf-logic-patch-"))
    for relative in SOURCE_FILES:
        destination = temporary / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, destination)
    return temporary


def pinned_source_image(checkout: Path, commit: str) -> dict[str, bytes]:
    return {relative: read_bytes(checkout, commit, relative) for relative in SOURCE_FILES}


def validate_source_image(root: Path, expected: dict[str, bytes]) -> None:
    for relative, contents in expected.items():
        require(
            (root / relative).read_bytes() == contents,
            f"source file differs from pinned commit: {relative}",
        )


def validate_post_image(root: Path) -> None:
    public_header = (root / "cpp/include/cudf/detail/binaryop.hpp").read_text(
        encoding="utf-8"
    )
    binaryop = (root / "cpp/src/binaryop/binaryop.cpp").read_text(encoding="utf-8")
    compiled = (root / "cpp/src/binaryop/compiled/binary_ops.cu").read_text(
        encoding="utf-8"
    )
    for declaration in (
        "struct CUDF_EXPORT nullable_boolean_view",
        "struct CUDF_EXPORT async_nullable_boolean_result",
        "CUDF_EXPORT async_nullable_boolean_result nullable_boolean_not_async(",
        "CUDF_EXPORT async_nullable_boolean_result null_logical_binary_operation_async(",
    ):
        require(
            declaration in public_header,
            f"missing async detail contract: {declaration}",
        )
    require(
        "rmm::device_buffer data;" in public_header
        and "rmm::device_buffer null_mask;" in public_header
        and "size_type size;" in public_header,
        "async detail result does not own separate data and validity buffers",
    )
    for field in (
        "bool const* data;",
        "bitmask_type const* null_mask;",
        "size_type null_mask_offset;",
        "bool is_scalar;",
    ):
        require(field in public_header, f"async Boolean view lost field: {field}")

    async_body = compiled.split("namespace detail {", 1)[1]
    require("if (size == 0) {" in async_body, "empty async logic lost its fast path")
    require(
        "rmm::device_buffer{static_cast<std::size_t>(size) * sizeof(bool), stream, mr}"
        in async_body
        and "create_null_mask(size, mask_state::ALL_VALID, stream, mr)" in async_body
        and async_body.count("rmm::device_buffer{0, stream, mr}") == 3
        and re.search(r"rmm::device_buffer\s*(?:\{\s*\}|\(\s*\))", async_body) is None,
        "async result storage is not fully resource-routed",
    )
    require(
        "input.is_scalar || input.size == 0 ? size_type{0} : input.size - 1"
        in async_body
        and "input.null_mask_offset <= std::numeric_limits<size_type>::max() - max_input_row"
        in async_body
        and async_body.count("validate_nullable_boolean_input(") == 4,
        "Boolean mask indexing is not overflow-checked for every input path",
    )
    require(
        async_body.count("rmm::exec_policy_nosync(stream, mr)") == 2,
        "async NOT/binary launches do not use the supplied resource",
    )
    require(
        "(lhs_valid && !lhs_value) || (rhs_valid && !rhs_value)" in async_body
        and "(lhs_valid && lhs_value) || (rhs_valid && rhs_value)" in async_body,
        "async binary kernel no longer implements Kleene AND/OR validity",
    )
    require(
        "output_data[row] = valid && !nullable_boolean_value(input, row);" in async_body
        and "lhs_value && rhs_value" in async_body
        and "lhs_value || rhs_value" in async_body,
        "async kernels no longer implement Boolean NOT/AND/OR values",
    )
    require(
        "input.is_scalar ? size_type{0} : row" in async_body
        and "input.null_mask_offset + input_row" in async_body,
        "async Boolean view no longer honors scalar broadcast or mask offsets",
    )
    require(
        "cudf::get_current_device_resource_ref" not in async_body
        and "detail::null_count" not in async_body
        and "null_count(" not in async_body
        and "cudaDeviceSynchronize" not in async_body
        and "cudaStreamSynchronize" not in async_body
        and "stream.synchronize" not in async_body
        and ".value(" not in async_body
        and "get_value(" not in async_body
        and "size_type{-1}" not in async_body
        and "UNKNOWN_NULL_COUNT" not in async_body,
        "async detail path reads host state, synchronizes, or stores an invalid count",
    )
    require(
        "out->set_null_count(cudf::detail::null_count(" in binaryop,
        "public owning binary operation no longer materializes an accurate null count",
    )


def mutation_checks(root: Path) -> int:
    mutations = (
        (
            "cpp/src/binaryop/compiled/binary_ops.cu",
            "create_null_mask(size, mask_state::ALL_VALID, stream, mr)",
            "create_null_mask(size, mask_state::ALL_VALID, stream, cudf::get_current_device_resource_ref())",
            1,
        ),
        (
            "cpp/src/binaryop/compiled/binary_ops.cu",
            "(lhs_valid && !lhs_value) || (rhs_valid && !rhs_value)",
            "(lhs_valid && !lhs_value)",
            1,
        ),
        (
            "cpp/src/binaryop/compiled/binary_ops.cu",
            "(lhs_valid && lhs_value) || (rhs_valid && rhs_value)",
            "(lhs_valid && lhs_value)",
            1,
        ),
        (
            "cpp/src/binaryop/compiled/binary_ops.cu",
            "output_data[row] = valid && !nullable_boolean_value(input, row);",
            "output_data[row] = valid && nullable_boolean_value(input, row);",
            1,
        ),
        (
            "cpp/src/binaryop/compiled/binary_ops.cu",
            "rmm::exec_policy_nosync(stream, mr)",
            "rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref())",
            1,
        ),
        (
            "cpp/src/binaryop/compiled/binary_ops.cu",
            "input.null_mask_offset + input_row",
            "input_row",
            1,
        ),
        (
            "cpp/include/cudf/detail/binaryop.hpp",
            "CUDF_EXPORT async_nullable_boolean_result nullable_boolean_not_async(",
            "async_nullable_boolean_result nullable_boolean_not_async(",
            1,
        ),
        (
            "cpp/src/binaryop/compiled/binary_ops.cu",
            "if (result.size == 0) { return result; }",
            "if (result.size == 0) { return result; }\n  stream.synchronize();",
            1,
        ),
        (
            "cpp/src/binaryop/compiled/binary_ops.cu",
            "input.null_mask_offset <= std::numeric_limits<size_type>::max() - max_input_row",
            "input.null_mask_offset <= std::numeric_limits<size_type>::max()",
            1,
        ),
        (
            "cpp/src/binaryop/compiled/binary_ops.cu",
            "rmm::device_buffer{0, stream, mr}",
            "rmm::device_buffer{}",
            1,
        ),
    )
    rejected = 0
    for relative, before, after, occurrence in mutations:
        path = root / relative
        original = path.read_text(encoding="utf-8")
        offset = -1
        for _ in range(occurrence):
            offset = original.find(before, offset + 1)
            require(offset >= 0, f"mutation preimage missing: {relative}")
        mutated = original[:offset] + after + original[offset + len(before) :]
        path.write_text(mutated, encoding="utf-8")
        try:
            try:
                validate_post_image(root)
            except ValueError:
                rejected += 1
            else:
                raise ValueError(f"source mutation escaped validation: {relative}")
        finally:
            path.write_text(original, encoding="utf-8")
    return rejected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--prerequisite-patch", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--compiled-object", type=Path)
    args = parser.parse_args()

    checkout, commit = args.checkout.resolve(), args.commit
    try:
        require_commit(checkout, commit)
        source = Path(tempfile.mkdtemp(prefix="cugeo-geometry-cudf-logic-pinned-"))
        try:
            materialize(checkout, commit, sorted(SOURCE_FILES), source)
            validate(args, checkout, commit, source)
        finally:
            shutil.rmtree(source)
    except (PinnedSourceError, ValueError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", None) or getattr(error, "stdout", None) or ""
        raise SystemExit(f"logic patch contract at cuDF {commit}: {error} {detail}".strip())


def validate(args: argparse.Namespace, checkout: Path, commit: str, source: Path) -> None:
    prerequisite = args.prerequisite_patch.resolve()
    patch = args.patch.resolve()
    require(
        (source / "VERSION").read_text(encoding="ascii").strip().startswith("26.12."),
        f"cuDF {commit} is not 26.12",
    )

    patch_text = patch.read_text(encoding="utf-8")
    require(changed_files(patch_text) == PATCHED_FILES, "patch file scope changed")
    require(
        "cpp/include/cudf/binaryop.hpp" not in patch_text,
        "stable binary-op API changed",
    )
    require("cpp/include/cudf/unary.hpp" not in patch_text, "stable unary API changed")
    require(
        changed_files(prerequisite.read_text(encoding="utf-8")) == PREREQUISITE_FILES,
        "equality prerequisite patch identity/scope changed",
    )
    require(
        hashlib.sha256(prerequisite.read_bytes()).hexdigest() == PREREQUISITE_SHA256,
        "equality prerequisite patch digest changed",
    )
    for relative in SOURCE_FILES:
        require(
            (source / relative).is_file(), f"missing pinned source file: {relative}"
        )
    expected_source = pinned_source_image(checkout, commit)
    validate_source_image(source, expected_source)

    exported_symbols_checked = False
    if args.compiled_object is not None:
        symbols = subprocess.run(
            [
                "readelf",
                "--wide",
                "--syms",
                "--demangle",
                str(args.compiled_object.resolve()),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        for name in (
            "cudf::detail::nullable_boolean_not_async(",
            "cudf::detail::null_logical_binary_operation_async(",
        ):
            matching = [line for line in symbols.splitlines() if name in line]
            require(
                any(" GLOBAL " in line and " DEFAULT " in line for line in matching),
                f"compiled detail symbol is not globally/default visible: {name}",
            )
        exported_symbols_checked = True

    run_patch(source, prerequisite, "--forward", "--dry-run")
    copied = copy_source(source)
    try:
        dirty_control = sorted(SOURCE_FILES)[0]
        dirty_path = copied / dirty_control
        clean_bytes = dirty_path.read_bytes()
        dirty_path.write_bytes(clean_bytes + b"\n")
        try:
            validate_source_image(copied, expected_source)
        except ValueError:
            dirty_source_mutation_rejected = True
        else:
            raise ValueError("dirty pinned-source mutation escaped validation")
        finally:
            dirty_path.write_bytes(clean_bytes)

        run_patch(copied, prerequisite, "--forward")
        prerequisite_image = {
            relative: (copied / relative).read_bytes() for relative in COPY_FILES
        }
        run_patch(copied, patch, "--forward", "--dry-run")
        run_patch(copied, patch, "--forward")
        validate_post_image(copied)
        rejected_mutations = mutation_checks(copied)

        run_patch(copied, patch, "--reverse", "--dry-run")
        run_patch(copied, patch, "--reverse")
        for relative, expected in prerequisite_image.items():
            require(
                (copied / relative).read_bytes() == expected,
                f"logic reverse did not restore prerequisite image: {relative}",
            )
        run_patch(copied, prerequisite, "--reverse", "--dry-run")
        run_patch(copied, prerequisite, "--reverse")
        for relative in SOURCE_FILES:
            require(
                (copied / relative).read_bytes() == expected_source[relative],
                f"full reverse did not restore pinned source: {relative}",
            )
    finally:
        shutil.rmtree(copied)

    print(
        json.dumps(
            {
                "async_detail_api": [
                    "cudf::detail::nullable_boolean_not_async",
                    "cudf::detail::null_logical_binary_operation_async",
                ],
                "commit": commit,
                "compiled_exported_symbols_checked": exported_symbols_checked,
                "dirty_source_mutation_rejected": dirty_source_mutation_rejected,
                "patch": str(patch),
                "patched_files": sorted(PATCHED_FILES),
                "prerequisite_patch": str(prerequisite),
                "public_owning_null_count": "exact",
                "product_path": "private async data-and-mask only",
                "rejected_source_mutations": rejected_mutations,
                "reverse_contract": "pass",
                "stable_binaryop_api_changed": False,
                "stable_unary_api_changed": False,
                "source_contract": "pass",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
