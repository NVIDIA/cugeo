# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate private S2C direct expectations using an already acquired Sen2VM JAR.

An external packet JSON supplies java, jar, product, gipp, dem, geoid,
utc_history, native_library_directories, detectors, and hashed resources
(path/sha256). Required sources are never fetched. Output must be a new private
directory outside the source packet. Native cuGeo physics is never imported.
The JAR writes only to an independent product copy. Available source provenance
and missing SXGeo/orekit-tools rebuild correspondence remain packet metadata.
An optional integer velocity delta in mm/s changes only GPS velocities in the
copy. It requires nonempty XYZ position-refining polynomials and an
independently run baseline receipt. The reference must demonstrate a finite-node
signal above twice the native tolerance. Explicit analytic constant-position
fixtures are marked synthetic in receipts and never represent authentic calibration.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

JAR = "8c5ac6bfd7bd7adee56092dd6c48d64914bd6ff1deaf0d9e7c272b53c8a5b7c1"
GEOID = "db493027562c9b004d7220fa881f5603adada4e1c5029b933fa7de4547b0e78d"
UTC = "518db19dfd8ee6847dd3397ac8baf626894794c572184eabf0c178cfaa4df36d"
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def datastrip_path(product):
    paths = list((product/"DATASTRIP").glob("*/*.xml"))
    assert len(paths) == 1, "one datastrip is required for a refining control"
    return paths[0]


def analytic_position(product, coefficients):
    assert len(coefficients) == 3 and all(math.isfinite(v) for v in coefficients)
    path = datastrip_path(product)
    source = path.read_bytes()
    positions = [node for node in ET.fromstring(source).iter() if node.tag.rsplit("}",1)[-1] == "Spacecraft_Position"]
    assert len(positions) == 1 and not len(positions[0]) and not (positions[0].text or "").strip()
    tag = rb"(?P<name>(?:[A-Za-z_][\w.-]*:)?Spacecraft_Position)"
    def replace(match):
        name = match["name"]
        prefix = name.rsplit(b":",1)[0]+b":" if b":" in name else b""
        def element(key, value):
            return b"<"+prefix+key+b">"+value+b"</"+prefix+key+b">"
        contents = b"".join(element(axis.encode(), element(b"DEGREE",b"0")+
            element(b"COEFFICIENTS",repr(value).encode())) for axis,value in zip("XYZ",coefficients))
        return b"<"+name+(match["attrs"] or b"")+b">"+contents+b"</"+name+b">"
    mutated, count = re.subn(rb"<"+tag+rb"(?P<attrs>\s[^>]*?)?\s*(?:/>|>\s*</(?P=name)\s*>)", replace, source)
    assert count == 1
    ET.fromstring(mutated)
    path.write_bytes(mutated)
    return dict(synthetic_fixture=True, constant_refining_xyz_metres=coefficients,
        original_sha256=hashlib.sha256(source).hexdigest(), mutated_path=str(path), mutated_sha256=digest(path))


def perturb_velocity(product, delta):
    assert len(delta) == 3 and any(delta) and all(type(v) is int for v in delta)
    path = datastrip_path(product)
    source = path.read_bytes()
    root = ET.fromstring(source)
    local = lambda node: node.tag.rsplit("}", 1)[-1]
    positions = [node for node in root.iter() if local(node) == "Spacecraft_Position"]
    assert len(positions) == 1
    axes = {local(node): node for node in positions[0]}
    for name in ("X", "Y", "Z"):
        coefficients = [node for node in axes[name].iter() if local(node) == "COEFFICIENTS"]
        assert coefficients and any((node.text or "").strip() for node in coefficients), "nonempty position refining required"
    points = [node for node in root.iter() if local(node) == "GPS_Point"]
    count = len(points)
    assert count > 1
    for point in points:
        velocities = [node for node in point.iter() if local(node) == "VELOCITY_VALUES"]
        assert len(velocities) == 1 and velocities[0].attrib.get("unit") == "mm/s"
    def replace(match):
        velocity = list(map(int, match[2].split()))
        assert len(velocity) == 3
        adjusted = [v+d for v, d in zip(velocity, delta)]
        assert all(-(1 << 63) <= v < (1 << 63) for v in adjusted)
        return match[1]+" ".join(map(str, adjusted)).encode()+match[3]
    tag = rb"(?:[A-Za-z_][\w.-]*:)?VELOCITY_VALUES"
    velocity_pattern = rb"(<"+tag+rb"\b[^>]*>)([^<]*)(</"+tag+rb"\s*>)"
    changed = 0
    def replace_point(match):
        nonlocal changed
        inner, replaced = re.subn(velocity_pattern, replace, match[2])
        assert replaced == 1, "one velocity field is required per GPS point"
        changed += replaced
        return match[1]+inner+match[3]
    gps_tag = rb"(?:[A-Za-z_][\w.-]*:)?GPS_Point"
    mutated, replaced_points = re.subn(rb"(<"+gps_tag+rb"\b[^>]*>)(.*?)(</"+gps_tag+rb"\s*>)",
        replace_point, source, flags=re.DOTALL)
    assert changed == replaced_points == count, "every supplied GPS velocity must be perturbed exactly once"
    ET.fromstring(mutated)
    path.write_bytes(mutated)
    return dict(delta_mm_per_second=delta, gps_points=changed, original_sha256=hashlib.sha256(source).hexdigest(),
                mutated_path=str(path), mutated_sha256=digest(path), nonempty_spacecraft_position_refining=True)


def generate(packet, output, velocity_delta=None, baseline=None, synthetic_position=None):
    assert digest(packet["jar"]) == JAR
    assert digest(packet["geoid"]) == GEOID and digest(packet["utc_history"]) == UTC
    assert packet["resources"] and packet["detectors"]
    for resource in packet["resources"]:
        assert digest(resource["path"]) == resource["sha256"], resource["path"]
    product = Path(packet["product"]).resolve(strict=True)
    output = output.resolve()
    assert not output.exists() and not output.is_relative_to(product)
    output.mkdir(parents=True)
    shutil.copytree(product, output/"product.SAFE")
    position = analytic_position(output/"product.SAFE", synthetic_position) if synthetic_position is not None else None
    control = None
    if velocity_delta is not None:
        assert baseline is not None, "velocity control requires an independently run baseline receipt"
        control = perturb_velocity(output/"product.SAFE", velocity_delta)
    configuration = dict(l1b_product=str(output/"product.SAFE"), gipp_folder=packet["gipp"],
        dem=packet["dem"], geoid=packet["geoid"], operation="direct", iers="",
        steps={"10m_bands":256., "20m_bands":256., "60m_bands":256.},
        export_alt=True, grids_overwriting=True, auto_gipp_selection=True,
        deactivate_available_refining=False, deactivate_ins_raw_shift=False)
    (output/"config.json").write_text(json.dumps(configuration, indent=2)+"\n")
    (output/"params.json").write_text(json.dumps(dict(bands=BANDS,detectors=packet["detectors"]),indent=2)+"\n")
    command = [packet["java"], "-Djava.library.path="+os.pathsep.join(packet["native_library_directories"]),
        "-jar", packet["jar"], "-c", str(output/"config.json"), "-p", str(output/"params.json")]
    environment = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(packet["native_library_directories"]))
    with (output/"sen2vm.log").open("w") as log:
        completed = subprocess.run(command, cwd=packet["reference_working_directory"], env=environment,
                                   stdout=log, stderr=subprocess.STDOUT)
    assert completed.returncode == 0, "independent reference failed; retained log is not a pass"
    import numpy as np
    from osgeo import gdal
    gdal.UseExceptions()
    records = []
    for detector in packet["detectors"]:
        for band in BANDS:
            files = list((output/"product.SAFE"/"GRANULE").glob(f"*D{detector}_*/GEO_DATA/*_{band}.tif"))
            assert files, (detector, band, "missing independent ground grid")
            for path in files:
                source = gdal.Open(str(path))
                values = source.ReadAsArray()
                assert values.dtype == np.float64 and values.ndim == 3 and values.shape[0] == 3
                finite = np.isfinite(values).all(axis=0) & (values[0] != -32768)
                assert values.size and finite.any(), "independent grid compared no finite nodes"
                records.append(dict(path=str(path), sha256=digest(path), band=band, detector=detector,
                    shape=list(values.shape), finite_nodes=int(finite.sum()), failed_nodes=int((~finite).sum()),
                    granule=path.parent.parent.name, raw_tiff_metadata=source.GetMetadata()))
    pairs = []
    if control is not None:
        previous = json.loads(baseline.read_text())
        assert previous["reference_jar_sha256"] == JAR and previous["resources"] == packet["resources"]
        assert previous.get("velocity_control") is None
        assert previous.get("synthetic_position") == position or (position is not None and
            previous["synthetic_position"]["constant_refining_xyz_metres"] == position["constant_refining_xyz_metres"])
        originals = {(r["band"], r["detector"], r["granule"]): r for r in previous["grids"]}
        from math import pi
        def xyz(values):
            longitude, latitude, height = values
            longitude, latitude = longitude*pi/180., latitude*pi/180.
            f = 1./298.257223563
            e2 = f*(2.-f)
            radius = 6378137./np.sqrt(1.-e2*np.sin(latitude)**2)
            return np.stack(((radius+height)*np.cos(latitude)*np.cos(longitude),
                (radius+height)*np.cos(latitude)*np.sin(longitude),
                (radius*(1.-e2)+height)*np.sin(latitude)), axis=-1)
        signals = []
        assert len(originals) == len(records)
        for record in records:
            original = originals[(record["band"], record["detector"], record["granule"])]
            assert digest(original["path"]) == original["sha256"]
            before = gdal.Open(original["path"]).ReadAsArray()
            after = gdal.Open(record["path"]).ReadAsArray()
            assert before.shape == after.shape
            valid_before = np.isfinite(before).all(axis=0) & (before[0] != -32768)
            valid_after = np.isfinite(after).all(axis=0) & (after[0] != -32768)
            both = valid_before & valid_after
            assert both.any(), "refining control has no compared finite nodes"
            distance = np.linalg.norm(xyz(before[:, both])-xyz(after[:, both]),axis=-1)
            signals.append(dict(band=record["band"], detector=record["detector"], granule=record["granule"],
                minimum_ecef_metres=float(distance.min()),maximum_ecef_metres=float(distance.max()), validity_changes=int(np.count_nonzero(valid_before != valid_after))))
            pairs.append(dict(baseline_grid=original,velocity_grid=record,nodes=int(both.sum()),
                minimum_ecef_signal_metres=float(distance.min()),maximum_ecef_signal_metres=float(distance.max()),
                validity_changes=int(np.count_nonzero(valid_before != valid_after))))
        assert any(s["maximum_ecef_metres"] > .002 for s in signals), "velocity perturbation has no signal above twice the native tolerance"
        control.update(baseline=dict(path=str(baseline), sha256=digest(baseline)), independent_signals=signals)
    receipt = dict(reference_jar_sha256=JAR, geoid_sha256=GEOID, utc_history_sha256=UTC,
        command=command, returncode=completed.returncode, grids=records, resources=packet["resources"],
        provenance=packet["provenance"], synthetic_fixture=position is not None or packet.get("synthetic_fixture",False),
        constant_refining_xyz_metres=None if position is None else position["constant_refining_xyz_metres"],
        velocity_delta_mm_per_second=velocity_delta or [0,0,0],
        minimum_ecef_signal_metres=None if control is None else min(s["minimum_ecef_metres"] for s in signals),
        maximum_ecef_signal_metres=None if control is None else max(s["maximum_ecef_metres"] for s in signals),
        synthetic_position=position, velocity_control=control, native_qualified=False)
    metadata = datastrip_path(output/"product.SAFE")
    receipt["mutated_datastrip"] = dict(path=str(metadata),sha256=digest(metadata),bytes=metadata.stat().st_size)
    (output/"reference.json").write_text(json.dumps(receipt,indent=2)+"\n")
    for index,pair in enumerate(pairs):
        pair.update(synthetic_fixture=receipt["synthetic_fixture"],
            constant_refining_xyz_metres=receipt["constant_refining_xyz_metres"],
            velocity_delta_mm_per_second=receipt["velocity_delta_mm_per_second"],
            baseline_execution=dict(path=str(baseline),sha256=digest(baseline)),
            velocity_execution=dict(path=str(output/"reference.json"),sha256=digest(output/"reference.json")),
            native_qualified=False)
        (output/f"refining-control-{index}.json").write_text(json.dumps(pair,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--velocity-delta-mm-s",type=int,nargs=3,help="perturb only supplied GPS velocities in an isolated copy with nonempty position refining")
    parser.add_argument("--baseline-receipt",type=Path,help="independently run unperturbed reference.json")
    parser.add_argument("--synthetic-position-metres",type=float,nargs=3,help="explicit analytic XYZ constant-refining test inputs; never authentic calibration")
    arguments=parser.parse_args()
    generate(json.loads(arguments.packet.read_text()),arguments.output,arguments.velocity_delta_mm_s,arguments.baseline_receipt,
             arguments.synthetic_position_metres)
