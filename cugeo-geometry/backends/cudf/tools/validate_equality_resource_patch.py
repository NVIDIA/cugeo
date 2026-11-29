#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the bounded cuDF 26.12 equality resource-routing patch.

    validate_equality_resource_patch.py --checkout <cudf> --commit <sha> --patch <patch>

Reads the files the patch touches at <commit> from the cuDF git checkout through
pinned_cudf.py, never its HEAD or work tree, and applies, mutates and reverses the patch
on a temporary copy of them. Fails with a reason when the commit is not in the checkout,
the patch does not apply, or a post-image or reverse check fails.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pinned_cudf import PinnedSourceError, materialize, read_text, require_commit  # noqa: E402

PATCHED_FILES = {
    "cpp/include/cudf/detail/null_mask.cuh",
    "cpp/include/cudf/detail/null_mask.hpp",
    "cpp/src/bitmask/null_mask.cu",
    "cpp/src/binaryop/binaryop.cpp",
    "cpp/src/binaryop/compiled/binary_ops.cu",
    "cpp/src/binaryop/compiled/binary_ops.hpp",
    "cpp/src/binaryop/compiled/equality_ops.cu",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def changed_files(patch_text: str) -> set[str]:
    return set(re.findall(r"^\+\+\+ b/(.+)$", patch_text, flags=re.MULTILINE))


def apply_to_copy(source: Path, patch: Path) -> Path:
    temporary = Path(tempfile.mkdtemp(prefix="cugeo-geometry-cudf-equality-patch-"))
    for relative in PATCHED_FILES:
        destination = temporary / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, destination)
    subprocess.run(
        ["patch", "--batch", "--forward", "-p1", "-i", str(patch)],
        cwd=temporary,
        check=True,
        capture_output=True,
        text=True,
    )
    return temporary


def validate_post_image(root: Path) -> None:
    binaryop = (root / "cpp/src/binaryop/binaryop.cpp").read_text(encoding="utf-8")
    compiled = (root / "cpp/src/binaryop/compiled/binary_ops.cu").read_text(encoding="utf-8")
    header = (root / "cpp/src/binaryop/compiled/binary_ops.hpp").read_text(encoding="utf-8")
    equality = (root / "cpp/src/binaryop/compiled/equality_ops.cu").read_text(encoding="utf-8")
    masks = (root / "cpp/include/cudf/detail/null_mask.cuh").read_text(encoding="utf-8")
    masks_header = (root / "cpp/include/cudf/detail/null_mask.hpp").read_text(
        encoding="utf-8"
    )
    masks_source = (root / "cpp/src/bitmask/null_mask.cu").read_text(encoding="utf-8")

    require(
        "compiled::binary_operation(out_view, lhs, rhs, op, stream, mr)" in binaryop,
        "top-level binary operation does not forward the explicit resource",
    )
    require(
        compiled.count("operator_dispatcher(out, lhs, rhs, false, false, op, stream, mr)") == 1,
        "column/column equality does not reach the explicit-resource dispatcher",
    )
    require(
        compiled.count("scalar_to_column_view(lhs, stream, mr)") == 1
        and compiled.count("scalar_to_column_view(rhs, stream, mr)") == 1,
        "scalar equality auxiliary storage does not use the explicit resource",
    )
    require(
        header.count("rmm::device_async_resource_ref mr);") >= 4,
        "private explicit-resource overload declarations are incomplete",
    )
    require(
        equality.count("rmm::exec_policy_nosync(stream, mr)") == 4,
        "fixed-width equality execution policy still uses the current resource",
    )
    for expression in (
        "mutable_column_device_view::create(out, stream, mr)",
        "column_device_view::create(lhs, stream, mr)",
        "column_device_view::create(rhs, stream, mr)",
    ):
        require(expression in equality, f"missing routed equality temporary: {expression}")

    explicit_body = equality.split(
        "void dispatch_equality_op(mutable_column_view& out,", 1
    )[1].split(
        "void dispatch_equality_op(mutable_column_view& out,", 1
    )[0]
    require(
        "get_current_device_resource_ref" not in explicit_body,
        "explicit equality overload still reads the process-current resource",
    )
    require(
        "device_scalar<size_type> d_counter{0, stream, mr};" in masks
        and "make_device_uvector_async(masks, stream, mr)" in masks
        and "make_device_uvector_async(masks_begin_bits, stream, mr)" in masks,
        "nullable bitmask temporaries do not all use the explicit resource",
    )
    require(
        "CUDF_EXPORT rmm::device_buffer bitmask_and_async(table_view const& view,"
        in masks_header
        and "rmm::device_buffer bitmask_and_async(table_view const& view," in masks_source,
        "mask-only asynchronous AND detail API is incomplete",
    )
    require(
        "bitmask_binop_async(" in masks_source
        and "mask_size_bits, nullptr" in masks
        and "if (count_ptr != nullptr)" in masks,
        "mask-only path does not reuse the counter-optional libcudf bitmask kernel",
    )
    require(
        "destination_word &= set_least_significant_bits(num_bits_in_last_word + 1);"
        in masks,
        "mask kernel no longer clears trailing bits in the final word",
    )
    async_body = masks.split("void inplace_bitmask_binop_async(Binop op,", 2)[2].split(
        "template <typename Binop>\nsize_type inplace_bitmask_binop", 1
    )[0]
    require(
        "make_device_uvector_async(masks, stream, mr)" in async_body
        and "make_device_uvector_async(masks_begin_bits, stream, mr)" in async_body
        and "device_scalar" not in async_body
        and ".value(stream)" not in async_body
        and "get_current_device_resource_ref" not in async_body,
        "mask-only path allocates outside the explicit resource or obtains a host count",
    )
    require(
        "UNKNOWN_NULL_COUNT" not in masks
        and "UNKNOWN_NULL_COUNT" not in binaryop,
        "patch reintroduces the removed cuDF UNKNOWN_NULL_COUNT ABI",
    )


def mutation_checks(root: Path) -> int:
    mutations = (
        (
            "cpp/src/binaryop/binaryop.cpp",
            "compiled::binary_operation(out_view, lhs, rhs, op, stream, mr)",
            "compiled::binary_operation(out_view, lhs, rhs, op, stream)",
            1,
        ),
        (
            "cpp/src/binaryop/compiled/equality_ops.cu",
            "rmm::exec_policy_nosync(stream, mr)",
            "rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref())",
            1,
        ),
        (
            "cpp/include/cudf/detail/null_mask.cuh",
            "device_scalar<size_type> d_counter{0, stream, mr};",
            "device_scalar<size_type> d_counter{0, stream, cudf::get_current_device_resource_ref()};",
            1,
        ),
        (
            "cpp/include/cudf/detail/null_mask.cuh",
            "mask_size_bits, nullptr",
            "mask_size_bits, d_counter.data()",
            1,
        ),
        (
            "cpp/include/cudf/detail/null_mask.cuh",
            "make_device_uvector_async(masks, stream, mr)",
            "make_device_uvector_async(masks, stream, cudf::get_current_device_resource_ref())",
            2,
        ),
        (
            "cpp/src/bitmask/null_mask.cu",
            "return cudf::detail::bitmask_binop_async(",
            "return cudf::detail::bitmask_binop(",
            1,
        ),
        (
            "cpp/include/cudf/detail/null_mask.cuh",
            "destination_word &= set_least_significant_bits(num_bits_in_last_word + 1);",
            "destination_word = destination_word;",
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


def reverse_and_compare(root: Path, source: Path, patch: Path) -> None:
    subprocess.run(
        ["patch", "--batch", "--reverse", "--dry-run", "-p1", "-i", str(patch)],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["patch", "--batch", "--reverse", "-p1", "-i", str(patch)],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    for relative in PATCHED_FILES:
        require(
            (root / relative).read_bytes() == (source / relative).read_bytes(),
            f"reverse application did not restore pinned source: {relative}",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--patch", type=Path, required=True)
    args = parser.parse_args()

    checkout, commit = args.checkout.resolve(), args.commit
    patch = args.patch.resolve()
    try:
        require_commit(checkout, commit)
        require(read_text(checkout, commit, "VERSION").strip().startswith("26.12."),
                f"cuDF {commit} is not 26.12")
        pinned = Path(tempfile.mkdtemp(prefix="cugeo-geometry-cudf-equality-pinned-"))
        try:
            materialize(checkout, commit, sorted(PATCHED_FILES), pinned)
            validate(pinned, patch, commit)
        finally:
            shutil.rmtree(pinned)
    except (PinnedSourceError, ValueError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", None) or getattr(error, "stdout", None) or ""
        raise SystemExit(f"equality patch contract at cuDF {commit}: {error} {detail}".strip())


def validate(source: Path, patch: Path, commit: str) -> None:
    patch_text = patch.read_text(encoding="utf-8")
    require(changed_files(patch_text) == PATCHED_FILES, "patch file scope changed")
    require("cpp/include/cudf/binaryop.hpp" not in patch_text, "stable binary-op API changed")
    for relative in PATCHED_FILES:
        require((source / relative).is_file(), f"missing pinned source file: {relative}")

    subprocess.run(
        ["patch", "--batch", "--forward", "--dry-run", "-p1", "-i", str(patch)],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    )
    copied = apply_to_copy(source, patch)
    try:
        validate_post_image(copied)
        rejected_mutations = mutation_checks(copied)
        reverse_and_compare(copied, source, patch)
    finally:
        shutil.rmtree(copied)

    print(json.dumps({
        "commit": commit,
        "patch": str(patch),
        "patched_files": sorted(PATCHED_FILES),
        "detail_api_added": "cudf::detail::bitmask_and_async",
        "rejected_source_mutations": rejected_mutations,
        "reverse_contract": "pass",
        "stable_binaryop_api_changed": False,
        "source_contract": "pass",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
