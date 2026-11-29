# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check host value observations from Rasterio 1.4.4 linked to GDAL 3.10.3.

Run from the raster uv project with --reference-python pointing to an isolated
reference interpreter. Only that subprocess imports Rasterio. Its linked GDAL
is recorded separately from the native metadata oracle, GDAL 3.8.4.
"""

import argparse
from collections.abc import MutableMapping
import copy
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

PATH = Path(__file__).resolve().parents[1] / "tests/data/metadata_values/reference.json"
REFERENCE = {"rasterio": "1.4.4", "linked_gdal": "3.10.3"}


def cases():
    return {
        "profiles": [
            {"data": {}, "keywords": {}},
            {"data": {"driver": "GTiff", "dtype": "uint16", "nodata": None,
                      "width": 7, "height": 3, "count": 2, "crs": None,
                      "tiled": False}, "keywords": {"width": 9, "compress": "lzw"}},
            {"data": [["width", 1], ["height", 2], ["width", 3]],
             "keywords": {"count": 0}},
            {"data": {"雪": "a=b & λ", "": "", "nested": [None, {"x": 2.5}]},
             "keywords": {}},
            {"data": {"affine": [1, 0, 0, 0, 1, 0]}, "keywords": {}},
            {"data": {}, "keywords": {"affine": None, "transform": None}},
            {"data": {"Affine": "case-sensitive", "transform": None}, "keywords": {}},
        ],
        "profile_errors": [
            "assign_affine", "update_mapping_affine", "update_pairs_affine",
            "update_keyword_affine", "setdefault_affine", "missing", "delete_missing",
            "construct_none", "construct_bad_pairs", "update_none",
            "ior_affine", "or_affine", "fromkeys_affine",
        ],
        "bounds": [
            [-3.5, -2, 8, 9.25], [10, 35, -4, 20], [0, 0, 0, 0],
        ],
        "bounds_errors": ["assign_field", "delete_field", "assign_item", "short", "long"],
        "enum_errors": [-1, 26, 29, 38, "red", None],
    }


def observe_profile(case, profile_type):
    source = copy.deepcopy(case["data"])
    value = profile_type(source, **case["keywords"])
    plain = dict(value)
    copies = []
    copy_errors = []
    for make_copy in (value.copy, lambda: copy.copy(value), lambda: profile_type(value)):
        try:
            copies.append(make_copy())
        except TypeError as error:
            copy_errors.append(type(error).__name__)
        else:
            copy_errors.append(None)
    result = {
        "items": list(map(list, value.items())),
        "mapping": isinstance(value, MutableMapping),
        "dict_equality": value == plain and plain == value,
        "keyword_expansion": (lambda **kwds: kwds)(**value) == plain,
        "copies_equal": all(item == plain for item in copies),
        "copies_owned": all(type(item) is profile_type for item in copies),
        "copy_errors": copy_errors,
    }
    for item in [value, plain, *copies]:
        item["outer_mutation"] = 99
        result.setdefault("detached_copies", []).append(
            all("outer_mutation" not in other for other in [value, plain, *copies]
                if other is not item)
        )
        del item["outer_mutation"]
    source.clear()
    result["detached_input"] = value == plain
    value.update([("width", 11), ("width", 13)], height=5)
    result["updated_items"] = list(map(list, value.items()))
    result["copies_unchanged"] = all(item == plain for item in copies)
    return result


def observe_profile_error(operation, profile_type):
    value = profile_type(width=7)
    try:
        if operation == "assign_affine":
            value["affine"] = None
        elif operation == "update_mapping_affine":
            value.update({"affine": None})
        elif operation == "update_pairs_affine":
            value.update([("affine", None)])
        elif operation == "update_keyword_affine":
            value.update(affine=None)
        elif operation == "setdefault_affine":
            value.setdefault("affine", None)
        elif operation == "missing":
            value["missing"]
        elif operation == "delete_missing":
            del value["missing"]
        elif operation == "construct_none":
            profile_type(None)
        elif operation == "construct_bad_pairs":
            profile_type([["width"]])
        elif operation == "update_none":
            value.update(None)
        elif operation == "ior_affine":
            value |= {"affine": None}
        elif operation == "or_affine":
            value = value | {"affine": None}
        elif operation == "fromkeys_affine":
            value = profile_type.fromkeys(["affine"], None)
        else:
            raise AssertionError("unknown profile observation")
    except (TypeError, ValueError, KeyError) as error:
        return {"error": type(error).__name__, "items": list(map(list, value.items()))}
    return {"error": None, "items": list(map(list, value.items()))}


def observe_profile_payload(profile_type):
    from affine import Affine

    transform = Affine(2, 1, 10, -1, -3, 20)
    source = {"transform": transform, "crs": None, "nested": ["雪", None]}
    value = profile_type(source)
    copied = value.copy()
    copied["nested"].append("shared")
    del copied["crs"]
    empty = profile_type()
    another = profile_type()
    empty["width"] = 7
    return {
        "transform_coefficients": list(copied["transform"]),
        "transform_preserved": value["transform"] is transform and copied["transform"] is transform,
        "source_nested": source["nested"],
        "profile_nested": value["nested"],
        "copy_nested": copied["nested"],
        "outer_delete_detached": "crs" in value and "crs" in source,
        "empty_independent": not another and dict(empty) == {"width": 7},
    }


def observe_bounds(fields, box_type):
    value = box_type(*fields)
    left, bottom, right, top = value
    keyword = box_type(top=fields[3], right=fields[2], bottom=fields[1], left=fields[0])
    return {
        "fields": list(value._fields),
        "values": list(value),
        "named": [value.left, value.bottom, value.right, value.top],
        "unpacked": [left, bottom, right, top],
        "tuple_equality": value == tuple(fields) and tuple(fields) == value,
        "tuple_type": isinstance(value, tuple),
        "keyword_equality": keyword == value,
        "hash_equality": hash(value) == hash(tuple(fields)),
    }


def observe_bounds_error(operation, box_type):
    value = box_type(1, 2, 3, 4)
    try:
        if operation == "assign_field":
            value.left = 8
        elif operation == "delete_field":
            del value.left
        elif operation == "assign_item":
            value[0] = 8
        elif operation == "short":
            box_type(1, 2, 3)
        elif operation == "long":
            box_type(1, 2, 3, 4, 5)
        else:
            raise AssertionError("unknown bounds observation")
    except (AttributeError, TypeError) as error:
        return type(error).__name__
    return None


def observe_enum(enum_type):
    return {
        "members": [[name, member.value, member.name]
                    for name, member in enum_type.__members__.items()],
        "iteration": [member.name for member in enum_type],
        "integer_behavior": all(
            isinstance(member, int) and int(member) == member.value
            and member == member.value and member.value == member
            and member + 2 == member.value + 2 and hash(member) == hash(member.value)
            and enum_type(member.value) is member and enum_type[name] is member
            and member is enum_type[member.name]
            for name, member in enum_type.__members__.items()
        ),
    }


def observe_enum_error(value, enum_type):
    try:
        enum_type(value)
    except (TypeError, ValueError) as error:
        return type(error).__name__
    return None


def generate():
    import rasterio
    from rasterio.coords import BoundingBox
    from rasterio.enums import ColorInterp
    from rasterio.profiles import Profile

    reference = {"rasterio": rasterio.__version__, "linked_gdal": rasterio.__gdal_version__}
    if reference != REFERENCE:
        raise RuntimeError(f"reference requires {REFERENCE}; observed {reference}")
    matrix = cases()
    if not all(matrix.values()):
        raise RuntimeError("empty reference observations")
    return {
        "schema": "cugeo.raster.metadata-values/1",
        "reference": {**reference, "python": platform.python_version(),
                      "implementation": platform.python_implementation()},
        "generator": {"path": "scripts/generate_metadata_values_reference.py",
                      "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "inputs": matrix,
        "profiles": [observe_profile(case, Profile) for case in matrix["profiles"]],
        "profile_errors": [
            observe_profile_error(case, Profile) for case in matrix["profile_errors"]
        ],
        "profile_payload": observe_profile_payload(Profile),
        "bounds": [observe_bounds(fields, BoundingBox) for fields in matrix["bounds"]],
        "bounds_errors": [
            observe_bounds_error(case, BoundingBox) for case in matrix["bounds_errors"]
        ],
        "enum": observe_enum(ColorInterp),
        "enum_errors": [observe_enum_error(value, ColorInterp) for value in matrix["enum_errors"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-python", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--observe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.observe:
        print(json.dumps(generate(), ensure_ascii=False, allow_nan=False))
        return
    if args.reference_python is None:
        parser.error("--reference-python is required")
    completed = subprocess.run(
        [str(args.reference_python.absolute()), "-I", "-B",
         str(Path(__file__).resolve()), "--observe"],
        capture_output=True, text=True,
    )
    if completed.returncode:
        sys.stderr.write(completed.stderr)
        raise SystemExit(completed.returncode)
    generated = json.loads(completed.stdout)
    if not generated["enum"]["members"] or not all(generated["inputs"].values()):
        raise RuntimeError("no value behavior compared")
    rendered = json.dumps(generated, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.check:
        if PATH.read_text() != rendered:
            raise SystemExit("metadata value observations differ from the pinned reference")
    else:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        PATH.write_text(rendered)
    print(f"metadata values: {sum(map(len, generated['inputs'].values()))} cases, "
          f"{len(generated['enum']['members'])} enum names; {generated['reference']}")


if __name__ == "__main__":
    main()
