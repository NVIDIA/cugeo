# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate first-party L1B XML against pinned external PSD15 XSD closures offline.

Generation-only tooling; xmlschema 3.4.3 and schema bundles are external inputs.
Normal host tests verify the recorded digests without loading xmlschema.
"""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/data/sentinel2_safe"
PIN = FIXTURES / "L1B_SCHEMA_VALIDATION.json"
XSD = "{http://www.w3.org/2001/XMLSchema}"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def closure(path, base, found):
    path = path.resolve()
    name = path.relative_to(base).as_posix()
    if name in found:
        return
    found[name] = digest(path)
    for child in ET.parse(path).getroot():
        if child.tag in (XSD + "import", XSD + "include", XSD + "redefine"):
            location = child.get("schemaLocation")
            if not location or ":" in location:
                raise ValueError("schema closure must resolve entirely through local files")
            closure(path.parent / location, base, found)


def validate(schemas, update=False):
    import xmlschema
    if xmlschema.__version__ != "3.4.3":
        raise ValueError("schema validation requires xmlschema 3.4.3")
    xml = next((FIXTURES / "L1B_SYNTHETIC").glob("*.xml"))
    variants = [FIXTURES / f"l1b_class_{value}.xml" for value in ("TEST", "T3ST")]
    checks = []
    for version in ("15.2", "15.1"):
        base = (schemas / version / f"S2-PDGS-CS-DI-PSD-V{version}_Schema").resolve()
        schema = base / "S2_PDI_Level-1B_Granule_Metadata.xsd"
        files = {}
        closure(schema, base, files)
        validator = xmlschema.XMLSchema(schema, allow="local")
        for document in [xml, *variants]:
            validator.validate(document)
        checks.append({"psd": version, "role": "primary" if version == "15.2" else "compatibility",
                       "schemas": dict(sorted(files.items())), "valid": True})
    result = {"validator": "xmlschema 3.4.3", "allow": "local",
              "xml": xml.relative_to(FIXTURES).as_posix(), "xml_sha256": digest(xml),
              "variants": [{"xml": path.relative_to(FIXTURES).as_posix(),
                            "xml_sha256": digest(path)} for path in variants],
              "checks": checks}
    if update:
        PIN.write_text(json.dumps(result, indent=2) + "\n")
    elif result != json.loads(PIN.read_text()):
        raise ValueError("L1B schema validation differs from pinned exact-byte evidence")
    print(f"L1B XML valid under both complete external closures: {result['xml_sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schemas", type=Path)
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    validate(args.schemas, args.update)
