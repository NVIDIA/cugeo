# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate merge-tier CRS model/key expectations with pinned GDAL 3.8.4."""

import argparse
import json
from pathlib import Path
import struct
import tempfile


def geokeys(path):
    data = Path(path).read_bytes()
    endian = "<" if data[:2] == b"II" else ">"
    if struct.unpack_from(endian + "H", data, 2)[0] != 42:
        raise AssertionError("CRS oracle requires a classic TIFF")
    offset = struct.unpack_from(endian + "I", data, 4)[0]
    count = struct.unpack_from(endian + "H", data, offset)[0]
    for index in range(count):
        tag, kind, size, payload = struct.unpack_from(endian + "HHII", data, offset + 2 + index * 12)
        if tag == 34735:
            if kind != 3 or size < 4:
                raise AssertionError("invalid GeoKey directory")
            values = struct.unpack_from(endian + str(size) + "H", data, payload)
            return {values[index]: values[index + 3] for index in range(4, size, 4)
                    if values[index + 1] == 0 and values[index + 2] == 1}
    raise AssertionError("no GeoKey directory compared")


def generate():
    from osgeo import gdal, osr

    if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
        raise RuntimeError("CRS oracle requires GDAL 3.8.4")
    gdal.UseExceptions()
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        for definition in ("EPSG:6318", "EPSG:4326", "EPSG:32631", "OGC:CRS84"):
            crs = osr.SpatialReference()
            crs.SetFromUserInput(definition)
            path = Path(directory) / "reference.tif"
            source = gdal.GetDriverByName("GTiff").Create(str(path), 4, 3, 1, gdal.GDT_UInt16)
            source.SetGeoTransform((0, 1, 0, 3, 0, -1))
            source.SetSpatialRef(crs)
            source = None
            keys = geokeys(path)
            rows.append({"definition": definition, "keys": {str(key): value for key, value in keys.items() if key in (1024, 2048, 3072)}})
    if not rows or any(len(row["keys"]) != 2 for row in rows):
        raise RuntimeError("incomplete CRS oracle")
    return json.dumps({"gdal": gdal.VersionInfo("RELEASE_NAME"), "cases": rows}, indent=2) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[1] / "tests/data/crs_writer.json"
    value = generate()
    if args.check:
        if not output.is_file() or output.read_text() != value:
            raise SystemExit("CRS writer oracle differs; regenerate with pinned GDAL")
    else:
        output.write_text(value)
