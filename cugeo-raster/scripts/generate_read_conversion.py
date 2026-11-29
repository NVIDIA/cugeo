# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate compact GDAL 3.8.4 read-conversion oracles; --check is read-only."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from scripts.dtype_model import classify_integer, converted

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tests/data/read_conversion"
TYPES = ("uint8", "uint16", "int16", "int32", "float32", "float64")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inputs(dtype):
    if np.dtype(dtype).kind in "iu":
        limits = np.iinfo(dtype)
        values = sorted({limits.min, limits.max, 0, 1, *(
            n for n in (-32769, -32768, -1, 127, 128, 254, 255, 256, 32767, 32768,
                        65535, 65536, 8388609, 16777217) if limits.min <= n <= limits.max)})
    else:
        values = [-math.inf, math.inf, math.nan, -0.0, 0.0, -8388609, 8388609,
                  -16777217, 16777217, -2147483649, 2147483648]
        for boundary in (-2147483648.0, -32768.0, 32767.0, 65535.0, 2147483647.0, -32768.5, -255.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5,
                         254.5, 255.5, 32767.5, 65535.5):
            value = np.array(boundary, dtype=dtype)
            values.extend([np.nextafter(value, np.array(-math.inf, dtype=dtype)).item(),
                           value.item(), np.nextafter(value, np.array(math.inf, dtype=dtype)).item()])
        tiny = np.nextafter(np.array(0, dtype=dtype), np.array(1, dtype=dtype)).item()
        values.extend([tiny, -tiny])
        if dtype == "float64":
            maximum = float.fromhex("0x1.fffffep+127")
            values.extend([maximum, math.nextafter(maximum, math.inf),
                           -math.nextafter(maximum, math.inf), math.nextafter(maximum, 0), 1e40, -1e40])
    row = np.array(values, dtype=dtype)
    if dtype == "float32":
        row.view("uint32")[2] = 0x7fc12345
    elif dtype == "float64":
        row.view("uint64")[2] = 0x7ff8abcd01234567
    return np.stack([np.stack([np.roll(row, b), np.roll(row[::-1], b)]) for b in range(3)])


def record(path, data):
    return dict(path=path, sha256=digest(data))


def expected_values(sampled, observed, source, destination, defects, *, workflow=None):
    expected = np.array([converted(float(v), destination) for v in sampled.ravel()],
                        dtype=destination).reshape(sampled.shape)
    if source == destination:
        expected = sampled.copy()
    if np.dtype(destination).kind in "iu":
        for index, (value, actual) in enumerate(zip(sampled.ravel(), observed.ravel(), strict=True)):
            defect = classify_integer(float(value), int(actual), source, destination)
            if defect:
                entry = dict(source=source, destination=destination, index=index,
                             kind=defect, observed=int(actual), expected=int(expected.ravel()[index]))
                if workflow is not None:
                    entry["workflow"] = workflow
                defects.append(entry)
    else:
        np.testing.assert_array_equal(observed, expected)
        np.testing.assert_array_equal(np.signbit(observed[observed == 0]), np.signbit(expected[expected == 0]))
    return expected


def reference_identity(directory):
    import importlib.metadata
    import os
    import platform
    import sysconfig
    import rasterio
    from rasterio._env import get_proj_data_search_paths

    evidence = json.loads((directory / "evidence-manifest.json").read_text())
    required = {"requirements.txt", "source.json", "build-provenance.json", "runtime-identity.json",
                "download.log", "install.log", "build.log", "pip-check.log", "probe.log"}
    assert set(evidence) == required
    for name, sha in evidence.items():
        assert Path(name).name == name and digest((directory / name).read_bytes()) == sha
    build = json.loads((directory / "build-provenance.json").read_text())
    identity = json.loads((directory / "runtime-identity.json").read_text())
    assert build["artifacts"]["rasterio-1.4.4.tar.gz"] == "c95424e2c7f009b8f7df1095d645c52895cd332c0c2e1b4c2e073ea28b930320"
    assert build["build_command"] and build["compiler"] and build["build_env"]
    import subprocess, sys
    subprocess.run(["uv", "pip", "check", "--python", sys.executable], check=True, capture_output=True)
    for name, sha in build["artifacts"].items():
        assert digest((directory / "artifacts" / name).read_bytes()) == sha
    data = directory / "proj-data"
    assert os.environ.get("PROJ_NETWORK") == "OFF"
    assert Path(os.environ["PROJ_DATA"]).resolve() == data.resolve()
    assert get_proj_data_search_paths() == [str(data)]
    assert {p.name for p in data.iterdir() if p.is_file()} == set(build["proj_data"])
    for name, sha in build["proj_data"].items():
        assert digest((data / name).read_bytes()) == sha
    assert build["proj_data"]["proj.db"] == "153ec8cd6041a94c5dda34bc517e0c6c7dda341720c467f3d157619a62527322"
    assert {name: importlib.metadata.version(name) for name in identity["packages"]} == identity["packages"]
    assert platform.python_version() == "3.12.3" and sysconfig.get_config_var("SOABI").startswith(identity["abi"])
    mapped = {str(Path(line.split()[-1]).resolve()) for line in Path("/proc/self/maps").read_text().splitlines() if "/" in line}
    for path, sha in identity["libraries"].items():
        assert str(Path(path).resolve()) in mapped and digest(Path(path).read_bytes()) == sha
    extensions = {p.name:digest(p.read_bytes()) for p in Path(rasterio.__file__).parent.glob("*.so")}
    assert extensions == {Path(p).name:sha for p,sha in identity["extensions"].items()}
    return dict(evidence=evidence, versions=identity["versions"], packages=identity["packages"],
                python=identity["python"], abi=identity["abi"], artifacts=build["artifacts"],
                native_libraries={Path(p).name:sha for p,sha in identity["libraries"].items()},
                extensions=extensions, proj_data=build["proj_data"], proj_metadata=build["proj_metadata"])


def generate(evidence):
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    versions = dict(rasterio=rasterio.__version__, gdal=rasterio.__gdal_version__, numpy=np.__version__)
    assert versions == dict(rasterio="1.4.4", gdal="3.8.4", numpy="2.2.6"), versions
    files, cases, defects, fixtures = {}, [], [], []
    files["environment.json"] = (json.dumps(reference_identity(evidence), indent=2, sort_keys=True)+"\n").encode()
    generator = record("../../../scripts/generate_read_conversion.py", Path(__file__).read_bytes())
    model = record("../../../scripts/dtype_model.py", (ROOT / "scripts/dtype_model.py").read_bytes())
    license_record = record("../../../LICENSE", (ROOT / "LICENSE").read_bytes())
    for source in TYPES:
        data = inputs(source)
        name = source + ".tif"
        with MemoryFile() as memory:
            with memory.open(driver="GTiff", width=data.shape[2], height=2, count=3,
                             dtype=source, transform=from_origin(0, 2, 1, 1)) as writer:
                writer.write(data)
                writer.scales = (2, 3, 4)
                writer.offsets = (10, 20, 30)
            files[name] = memory.read()
            arrays = dict(source=data)
            with memory.open() as reader:
                assert reader.driver == "GTiff"
                for destination in TYPES:
                    actual = reader.read(out_dtype=destination)
                    expected = expected_values(data, actual, source, destination, defects)
                    arrays["expected_" + destination] = expected
                    arrays["observed_" + destination] = actual
                    cases.append(dict(id=source+"->"+destination, source=name, oracle=source+".npz",
                                      source_dtype=source, destination_dtype=destination,
                                      owner="docs/array-contract.md#types-and-numerical-rules"))
        storage = io.BytesIO()
        np.savez(storage, **arrays)
        files[source+".npz"] = storage.getvalue()
        fixtures.append(dict(id="read-conversion."+source, artifact=record(name, files[name]),
            source=dict(id="synthetic-storage-boundaries", file=generator,
                provenance=dict(kind="first-party", origin="scripts/generate_read_conversion.py",
                    revision=generator["sha256"], retrieved_on="2026-11-17", description="Represented numeric boundaries and exact rational conversion model."),
                license=dict(name="Apache-2.0", url="https://www.apache.org/licenses/LICENSE-2.0", record=license_record,
                             redistribution="allowed", required_notice=None)),
            recipe=dict(kind="generation", id="read-conversion", version=generator["sha256"], seed=0,
                tool=dict(name="Rasterio/GDAL/NumPy", version="1.4.4/3.8.4/2.2.6"),
                command=["uv", "run", "python", "-m", "scripts.generate_read_conversion",
                         "--reference-evidence", "$REFERENCE_EVIDENCE"],
                options=dict(source_dtype=source), inputs=[generator, model]),
            structure=dict(format_family="tiff", container="tiff", width=data.shape[2], height=2, components=3,
                dtype=source, sample_bits=data.itemsize*8, byte_order="little", interleave="pixel", organization="strips",
                block=None, compression="uncompressed", predictor="1", levels=1,
                source_window=[0,0,data.shape[2],2], metadata=dict(scales=[2,3,4], offsets=[10,20,30])),
            oracle=dict(producer=dict(name="GDAL and exact rational IEEE model", version="3.8.4"),
                driver=dict(required="GTiff", observed="GTiff"), options=dict(destination_dtypes=TYPES, reference_environment=record("environment.json", files["environment.json"]),
                    permitted_defects=["missing_nan_guard", "vectorized_nan_clamp", "inexact_half_addition"]),
                pixels=record(source+".npz", files[source+".npz"]), status=None, expected_error=None),
            expectation=dict(support_classification="required", outcome="success", failure_phase=None,
                             destination_mutation="expected-output")))
    workflows = []
    for kind, source in [("ramp", t) for t in TYPES] + [("fill", t) for t in TYPES] + [("overview", "uint16"), ("precision", "float32")]:
        name = "overview" if kind == "overview" else kind + "_" + source
        data = np.array([[[0, 1], [0, 1]]], dtype=source) if kind in ("ramp", "precision") else np.array(
            [[[0, 1, 254, 255], [2, 0, 7, 9]], [[1, 0, 7, 9], [0, 2, 254, 255]]], dtype=source)
        if kind == "ramp" and source in ("int16", "int32"):
            data -= 1
        if kind == "precision":
            data[:, :, 0] = 0.1
        if kind == "overview":
            data = np.array([[[0, 255, 0, 255]] * 4], dtype=source)
        elif kind == "fill" and source != "uint8":
            data[..., -1] = 300
            if source.startswith("float"):
                data[:, 0, 1:3] = [0.49, 0.5]
        with MemoryFile() as memory:
            with memory.open(driver="GTiff", width=data.shape[-1], height=data.shape[-2], count=data.shape[0],
                             dtype=source, nodata=0 if kind == "fill" else None,
                             transform=from_origin(0, data.shape[-2], 1, 1)) as writer:
                writer.write(data)
                if kind == "overview":
                    writer.build_overviews([2], rasterio.enums.Resampling.average)
            files[name + ".tif"] = memory.read()
            arrays = dict(source=data)
            with memory.open() as reader:
                if kind == "fill":
                    arrays["masks"] = reader.read_masks()
                else:
                    sampled = reader.read(out_dtype=source, out_shape=(1,2,2) if kind == "overview" else (1,2,4),
                        resampling=rasterio.enums.Resampling.nearest if kind == "overview" else rasterio.enums.Resampling.bilinear)
                    arrays["sampled_source"] = sampled
                    for destination in TYPES:
                        actual = reader.read(out_dtype=destination, out_shape=(1,2,2) if kind == "overview" else (1,2,4),
                            resampling=rasterio.enums.Resampling.nearest if kind == "overview" else rasterio.enums.Resampling.bilinear)
                        arrays["expected_" + destination] = expected_values(
                            sampled, actual, source, destination, defects, workflow=name)
                        arrays["observed_" + destination] = actual
        storage = io.BytesIO()
        np.savez(storage, **arrays)
        files[name + ".npz"] = storage.getvalue()
        workflows.append(dict(id=name, kind=kind, source=name+".tif", oracle=name+".npz", source_dtype=source))
        import copy
        fixture = copy.deepcopy(next(f for f in fixtures if f["structure"]["dtype"] == source))
        fixture["id"] = "read-conversion." + name
        fixture["artifact"] = record(name+".tif", files[name+".tif"])
        fixture["recipe"]["options"] = dict(workflow=kind, source_dtype=source)
        fixture["structure"].update(width=data.shape[-1], height=data.shape[-2], components=data.shape[0],
            levels=2 if kind == "overview" else 1, source_window=[0,0,data.shape[-1],data.shape[-2]],
            metadata=dict(nodata=0 if kind == "fill" else None))
        fixture["oracle"]["pixels"] = record(name+".npz", files[name+".npz"])
        fixtures.append(fixture)
    nan_observations = []
    for width in (1, 3, 4, 8, 17, 32):
        with MemoryFile() as memory:
            with memory.open(driver="GTiff", width=width, height=1, count=1, dtype="float32",
                             transform=from_origin(0,1,1,1)) as writer:
                writer.write(np.full((1,1,width), np.nan, "float32"))
            with memory.open() as reader:
                for destination in ("int16", "int32"):
                    actual = reader.read(out_dtype=destination)
                    kinds = [classify_integer(float("nan"), int(v), "float32", destination) for v in actual.ravel()]
                    nan_observations.append(dict(width=width, destination=destination, observed=actual.tolist(),
                                                 expected_zero=True, classifications=kinds))
    native = ["// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
              "// SPDX-License-Identifier: Apache-2.0", "", "const CONVERSION_CASES: &[ConversionCase] = &["]
    types = dict(zip(TYPES, ("U8", "U16", "I16", "I32", "F32", "F64")))
    for case in cases:
        with np.load(io.BytesIO(files[case["oracle"]]), allow_pickle=False) as arrays:
            expected = arrays["expected_" + case["destination_dtype"]]
            raw = expected.tobytes()
            native.append('ConversionCase { source: "' + case["source"] + '", dtype: NativeSampleType::' + types[case["destination_dtype"]] +
                ', shape: [' + ','.join(map(str, expected.shape)) + '], expected: &[' + ','.join(map(str, raw)) + '] },')
    native.append("];\n")
    import subprocess
    files["native.rs"] = subprocess.run(["rustfmt", "--edition", "2021", "--emit", "stdout"],
        input="\n".join(native).encode(), capture_output=True, check=True).stdout
    fill_observations = []
    for source in ("uint8", "float32"):
        for uniform in (False, True):
            data = np.zeros((1,1,3), source) if uniform else np.array([[[4,0,7]]], source)
            with MemoryFile() as memory:
                with memory.open(driver="GTiff", width=3, height=1, count=1, dtype=source, nodata=0,
                                 transform=from_origin(0,1,1,1)) as writer:
                    writer.write(data)
                with memory.open() as reader:
                    for fill in (-1, 300, 1.5, math.nan, math.inf):
                        for boundless in (False, True):
                            options = dict(out_dtype="uint8", fill_value=fill, boundless=boundless)
                            if boundless:
                                options["window"] = rasterio.windows.Window(-1,0,5,1)
                            try:
                                actual = reader.read(**options)
                            except (TypeError, ValueError, OverflowError) as error:
                                observation = dict(error=type(error).__name__)
                            else:
                                observation = dict(values=actual.tolist())
                            if boundless:
                                assert "values" in observation
                            elif fill == 1.5:
                                assert observation == dict(values=[[[1,1,1] if uniform else [4,1,7]]])
                            else:
                                assert observation == dict(error="TypeError")
                            pad = converted(fill,"uint8")
                            expected = [pad, 0, 0, 0, pad] if uniform and boundless else [pad,4,0,7,pad] if boundless else [pad]*3 if uniform else [4,pad,7]
                            if boundless:
                                assert observation["values"] == [[expected]]
                            fill_observations.append(dict(source=source, uniform=uniform, boundless=boundless,
                                fill=str(fill), reference=observation, model=expected,
                                difference=observation.get("values") != [[expected]]))
    files["reference.json"] = (json.dumps(dict(reference=versions, cases=cases, workflows=workflows, defects=defects, nan_observations=nan_observations, fill_observations=fill_observations), indent=2)+"\n").encode()
    files["SOURCE_MANIFEST.json"] = (json.dumps(dict(schema_version=1, manifest_type="curaster-fixture-oracle-manifest", **{"$schema":"https://curaster.local/schemas/fixture-oracle-manifest-v1.json"}, fixtures=fixtures), indent=2)+"\n").encode()
    return files


def provenance(files):
    return dict(generator=digest(Path(__file__).read_bytes()),
                model=digest((ROOT / "scripts/dtype_model.py").read_bytes()),
                files={name:digest(data) for name,data in sorted(files.items())})


def verify(directory=DEST):
    manifest = json.loads((directory/"manifest.json").read_text())
    names = manifest["files"]
    assert names and {"reference.json", "SOURCE_MANIFEST.json", "native.rs", "environment.json"} <= names.keys()
    assert all(Path(n).name == n for n in names)
    assert manifest == provenance({n:(directory/n).read_bytes() for n in names})
    reference = json.loads((directory/"reference.json").read_text())
    cases = reference["cases"]
    assert {(c["source_dtype"],c["destination_dtype"]) for c in cases} == {(s,d) for s in TYPES for d in TYPES}
    assert len(cases) == len({c["id"] for c in cases})
    assert set(names) == {"reference.json", "SOURCE_MANIFEST.json", "native.rs", "environment.json"} | {c[k] for c in cases + reference["workflows"] for k in ("source", "oracle")}
    return cases


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--reference-evidence", required=True, type=Path)
    args=parser.parse_args()
    files=generate(args.reference_evidence)
    manifest=(json.dumps(provenance(files), indent=2)+"\n").encode()
    if args.check:
        verify()
        assert (DEST/"manifest.json").read_bytes() == manifest
        assert all((DEST/n).read_bytes() == data for n,data in files.items())
    else:
        DEST.mkdir(parents=True, exist_ok=True)
        for n,data in files.items():
            (DEST/n).write_bytes(data)
        (DEST/"manifest.json").write_bytes(manifest)
    print(f"read conversion: {len(json.loads(files['reference.json'])['cases'])} pairs")


if __name__ == "__main__":
    main()
