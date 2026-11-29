# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate synthetic L1C and L2A XML against the four pinned ESA schema archives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import zipfile

if __package__:
    from scripts.validate_sentinel2_l1b_schema import XSD, closure, digest
else:
    from validate_sentinel2_l1b_schema import XSD, closure, digest


FIXTURES = Path(__file__).resolve().parents[1] / "tests/data/sentinel2_safe"
ARCHIVES = {
    "14.9": "d02c32d70fd3fc7688962b465ff335e858c7de554a35116c780d5bed67ed3c2e",
    "15.0": "e18d1f56d4eb336ad47cd35610c65684f605c142b7359d9ac4655d20f659cd35",
    "15.1": "384fa660fa5a35bfab3fb94b9c121fd64833b30d73cf32e3d03e6bc6a750e105",
    "15.2": "9b52406418a716be141d9db34d1b70c091889dbab44eeaf70ae66d185db91360",
}
PIN = FIXTURES / "SAFE_SCHEMA_VALIDATION.json"
VARIANTS = ("full", "subset", "omitted")
VALIDATOR = "xmlschema 3.4.3"


def item_locations(schema_file: Path, scope: str, family: str) -> dict[str, str]:
    dimap = schema_file.parent / "DICO" / f"{scope}-V{family}" / "PDGS/dimap/dimap2A.xsd"
    imports = ET.parse(dimap).findall(XSD + "import")
    item, = [entry for entry in imports if Path(entry.get("schemaLocation", "")).name == "item2A.xsd"]
    return {item.attrib["namespace"]: str((dimap.parent / item.attrib["schemaLocation"]).resolve())}


def verify_inventory(fixtures: Path) -> None:
    root = fixtures / "SCHEMA_VALID"
    versions = {root / version for version in ARCHIVES}
    expected = {directory / f"L{level}-{variant}.SAFE"
                for directory in versions for level in ("1C", "2A") for variant in VARIANTS}
    if set(root.glob("*")) != versions or set(root.glob("*/*")) != expected:
        raise ValueError("Unrecognized SAFE fixture inventory")


def fixture_xml(fixtures: Path, version: str, level: str, kind: str) -> tuple[Path, ...]:
    paths = []
    directories = [fixtures / "SCHEMA_VALID" / version / f"L{level}-{variant}.SAFE" for variant in VARIANTS]
    if version == "15.2":
        directories.append(fixtures / "SUBDATASETS" / f"L{level}.SAFE")
    for safe in directories:
        if kind == "product":
            path = safe / f"MTD_MSIL{level}.xml"
        else:
            path, = sorted(safe.glob("GRANULE/*/MTD_TL.xml"))
        paths.append(path)
    return tuple(paths)


def primary_schemas():
    for level in ("1C", "2A"):
        yield level, "product", "EUP", f"S2_User_Product_Level-{level}_Metadata.xsd"
        yield level, "tile", "PDI", f"S2_PDI_Level-{level}_Tile_Metadata.xsd"


def verify_evidence(fixtures: Path) -> None:
    """Check the validated XML inventory and exact bytes without the schemas."""
    verify_inventory(fixtures)
    evidence = json.loads((fixtures / PIN.name).read_text(encoding="utf-8"))
    if evidence["validator"] != VALIDATOR or evidence["allow"] != "local":
        raise ValueError("SAFE schema evidence requires the pinned local validator")
    for (version, sha), archive in zip(ARCHIVES.items(), evidence["archives"], strict=True):
        if (archive["psd"], archive["archive_sha256"]) != (version, sha):
            raise ValueError(f"SAFE schema evidence has the wrong PSD {version} archive identity")
        for (level, kind, scope, primary), check in zip(primary_schemas(), archive["checks"], strict=True):
            if (check["level"], check["kind"], check["primary"]) != (level, kind, primary):
                raise ValueError(f"SAFE schema evidence is missing PSD {version} L{level} {kind}")
            schemas = check["schemas"]
            if primary not in schemas or any(not re.fullmatch("[0-9a-f]{64}", sha) for sha in schemas.values()):
                raise ValueError(f"Invalid SAFE schema closure for PSD {version} L{level} {kind}")
            family = version.split(".")[0]
            dictionary = f"DICO/{scope}-V{family}/DataAccess/item"
            item = f"{dictionary}/item2A.xsd"
            namespace = f"https://psd-{family}.sentinel2.eo.esa.int/{dictionary}/"
            locations = {namespace: item} if level == "2A" else {}
            if check["locations"] != locations or any(path not in schemas for path in locations.values()):
                raise ValueError(f"Invalid SAFE item locations for PSD {version} L{level} {kind}")
            paths = fixture_xml(fixtures, version, level, kind)
            for path, document in zip(paths, check["documents"], strict=True):
                relative = path.relative_to(fixtures).as_posix()
                if document["path"] != relative or path.resolve() != path or document["sha256"] != digest(path):
                    raise ValueError(f"SAFE schema evidence does not match exact XML bytes for {relative}")


def validate_archive(archive: Path, expected: str, version: str) -> dict:
    import xmlschema

    if digest(archive) != expected:
        raise ValueError(f"Unexpected ESA PSD {version} schema archive SHA-256")
    with TemporaryDirectory() as directory:
        output = Path(directory)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(output)
        base, = sorted(output.glob("*_Schema"))
        family = version.split(".")[0]
        checks = []
        for level, kind, scope, name in primary_schemas():
            primary = base / name
            files = {}
            closure(primary, base, files)
            locations = item_locations(primary, scope, family) if level == "2A" else {}
            if any(Path(value).relative_to(base).as_posix() not in files for value in locations.values()):
                raise ValueError(f"PSD {version} L{level} {kind} item mapping escaped its import closure")
            validator = xmlschema.XMLSchema(primary, locations=locations, allow="local")
            documents = []
            for path in fixture_xml(FIXTURES, version, level, kind):
                validator.validate(path, use_location_hints=False)
                documents.append({"path": path.relative_to(FIXTURES).as_posix(), "sha256": digest(path)})
            checks.append({
                "level": level,
                "kind": kind,
                "primary": name,
                "locations": {key: Path(value).relative_to(base).as_posix() for key, value in locations.items()},
                "schemas": dict(sorted(files.items())),
                "documents": documents,
            })
    return {"psd": version, "archive_sha256": expected, "checks": checks}


def validate(directory: Path, *, update: bool = False) -> None:
    import xmlschema

    if xmlschema.__version__ != "3.4.3":
        raise ValueError("Schema validation requires xmlschema 3.4.3")
    verify_inventory(FIXTURES)
    result = {
        "validator": VALIDATOR,
        "allow": "local",
        "archives": [validate_archive(directory / f"{version}.zip", sha, version)
                     for version, sha in ARCHIVES.items()],
    }
    if update:
        PIN.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif result != json.loads(PIN.read_text(encoding="utf-8")):
        raise ValueError("SAFE schema validation differs from the pinned validation record")
    count = sum(len(check["documents"]) for archive in result["archives"] for check in archive["checks"])
    print(f"Validated {count} synthetic SAFE XML documents against {len(ARCHIVES)} exact ESA schema archives")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with the original schema ZIP per PSD version")
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    validate(args.directory, update=args.update)
