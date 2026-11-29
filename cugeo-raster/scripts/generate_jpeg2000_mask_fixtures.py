#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate independent JP2/SAFE source pixels and masks with GDAL 3.8.4.

Run as a module from cugeo-raster. --check regenerates into private temporary
storage and compares every artifact and provenance record byte for byte.
No cuGeo decoder, mask executor or ordinary fill wrapper supplies an oracle.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile
import xml.etree.ElementTree as ET

from scripts.generate_jpeg2000_qualification import (
    ROOT, bip_bytes, create_copy, file_record, require_jp2openjpeg, sha256, structure,
)

SCRIPT = Path(__file__).resolve()
DEST = ROOT / "tests/data/jpeg2000_masks"
SAFE_SEED = ROOT / "tests/data/sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE"


def generate(output: Path) -> None:
    import numpy as np
    from scripts.generate_sentinel2_safe_fixtures import XML_DECLARATION_AND_HEADER

    gdal, driver = require_jp2openjpeg()
    output.mkdir(parents=True, exist_ok=True)
    facts = {}
    rows = []

    def record(path, media="application/octet-stream"):
        return file_record(path.relative_to(output).as_posix(), sha256(path), media)

    def reference(path, name, *, nodata=None):
        gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
        physical = gdal.OpenEx(str(path), gdal.OF_RASTER, allowed_drivers=["JP2OpenJPEG"])
        if physical is None:
            raise RuntimeError(f"independent physical JP2OpenJPEG open failed: {path}")
        physical_nodata = [physical.GetRasterBand(i).GetNoDataValue()
                           for i in range(1, physical.RasterCount + 1)]
        physical = None
        gdal.SetConfigOption("GDAL_PAM_ENABLED", "YES")
        ds = gdal.OpenEx(str(path), gdal.OF_RASTER, allowed_drivers=["JP2OpenJPEG"])
        if ds is None or ds.GetDriver().ShortName != "JP2OpenJPEG":
            raise RuntimeError(f"independent JP2OpenJPEG open failed: {path}")
        dtype = ds.GetRasterBand(1).DataType
        if nodata is not None:
            # SAFE's native declaration is a source property, independent of
            # the component JP2's absent declaration. MEM supplies GDAL masks.
            masks = gdal.GetDriverByName("MEM").CreateCopy("", ds)
            for band in range(1, masks.RasterCount + 1):
                masks.GetRasterBand(band).SetNoDataValue(nodata)
        else:
            masks = ds
        pixels = output / (name + ".pixels.bip")
        pixels.write_bytes(bip_bytes(ds, gdal, dtype))
        mask_path = output / (name + ".masks.chw")
        mask_path.write_bytes(b"".join(
            masks.GetRasterBand(band).GetMaskBand().ReadRaster()
            for band in range(1, ds.RasterCount + 1)
        ))
        resolutions = []
        for index in range(ds.GetRasterBand(1).GetOverviewCount()):
            planes = [ds.GetRasterBand(band).GetOverview(index) for band in range(1, ds.RasterCount + 1)]
            pixel_path = output / f"{name}.discard{index + 1}.pixels.chw"
            pixel_path.write_bytes(b"".join(plane.ReadRaster() for plane in planes))
            reduced_mask_path = output / f"{name}.discard{index + 1}.masks.chw"
            if nodata is not None:
                reduced = gdal.GetDriverByName("MEM").Create(
                    "", planes[0].XSize, planes[0].YSize, len(planes), dtype)
                for band, plane in enumerate(planes, 1):
                    reduced.GetRasterBand(band).WriteRaster(
                        0, 0, plane.XSize, plane.YSize, plane.ReadRaster())
                    reduced.GetRasterBand(band).SetNoDataValue(nodata)
                reduced_masks = [reduced.GetRasterBand(band + 1) for band in range(len(planes))]
            else:
                reduced_masks = planes
            reduced_mask_path.write_bytes(b"".join(plane.GetMaskBand().ReadRaster() for plane in reduced_masks))
            resolutions.append({"discard_levels": index + 1, "shape": [ds.RasterCount, planes[0].YSize, planes[0].XSize], "pixels": record(pixel_path), "masks": record(reduced_mask_path)})
        return {
            "path": path.relative_to(output).as_posix(),
            "shape": [ds.RasterCount, ds.RasterYSize, ds.RasterXSize],
            "dtype": {gdal.GDT_Byte: "uint8", gdal.GDT_UInt16: "uint16"}[dtype],
            "colorinterp": [gdal.GetColorInterpretationName(ds.GetRasterBand(i).GetColorInterpretation()).lower()
                            for i in range(1, ds.RasterCount + 1)],
            "nodata": [masks.GetRasterBand(i).GetNoDataValue() for i in range(1, ds.RasterCount + 1)],
            "physical_nodata": physical_nodata,
            "flags": [masks.GetRasterBand(i).GetMaskFlags() for i in range(1, ds.RasterCount + 1)],
            "pixels": record(pixels), "masks": record(mask_path),
            "resolutions": resolutions,
        }

    options = ["REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=3", "YCC=NO", "GeoJP2=NO", "GMLJP2=NO"]
    nodata_cases = {"native_nodata", "native_nodata_u16", "native_nodata_tiled"}
    tiled_cases = {"native_nodata_tiled", "allvalid_tiled"}
    for name, dtype, bands, container in [
        ("allvalid_u8", "uint8", 3, "JP2"),
        ("allvalid_tiled", "uint8", 3, "JP2"),
        ("color_cdef", "uint8", 3, "JP2"),
        ("allvalid_u16", "uint16", 1, "JP2"),
        ("raw_u8", "uint8", 3, "J2K"),
        ("raw_u8_c1", "uint8", 1, "J2K"),
        ("raw_u8_c4", "uint8", 4, "J2K"),
        ("alpha", "uint8", 4, "JP2"),
        ("external", "uint8", 3, "JP2"),
        ("pam", "uint8", 3, "JP2"),
        ("native_nodata", "uint8", 3, "JP2"),
        ("native_nodata_u16", "uint16", 3, "JP2"),
        ("native_nodata_tiled", "uint8", 3, "JP2"),
        ("owned_extras", "uint8", 4, "JP2"),
    ]:
        width, height = ((257, 193) if dtype == "uint16" or name in tiled_cases else
                         (130, 98) if name == "raw_u8_c4" else (32, 16))
        source = gdal.GetDriverByName("MEM").Create("", width, height, bands, gdal.GDT_Byte if dtype == "uint8" else gdal.GDT_UInt16)
        y, x = np.indices((height, width))
        for band in range(bands):
            plane = ((x * 17 + y * 31 + band * 23) % 251).astype(dtype)
            plane[0, :4] = [0, 7, 0 if band == 0 else 19, 255 if dtype == "uint8" else 65535]
            if name in {"native_nodata_u16", "native_nodata_tiled"}:
                plane[20:40, 20:40] = 7 if band == 1 else 0
            if name == "alpha" and band == 3:
                plane[0, :4] = [0, 1, 128, 255]
            source.GetRasterBand(band + 1).WriteArray(plane)
            if bands >= 3:
                source.GetRasterBand(band + 1).SetColorInterpretation([
                    gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand,
                    gdal.GCI_Undefined if name == "owned_extras" else gdal.GCI_AlphaBand][band])
        path = output / (name + (".j2k" if container == "J2K" else ".jp2"))
        gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
        creation = [*options, "CODEC=" + container]
        if name == "owned_extras":
            creation.append("ALPHA=NO")
        if dtype == "uint16" or name == "raw_u8_c4" or name in tiled_cases:
            creation.extend(["BLOCKXSIZE=128", "BLOCKYSIZE=128"])
        create_copy(driver, path, source, creation)
        if name == "color_cdef":
            encoded = path.read_bytes()
            marker = encoded.index(b"jp2h") - 4
            size = struct.unpack_from(">I", encoded, marker)[0]
            entries = b"".join(struct.pack(">HHH", band, 0, band + 1) for band in range(bands))
            cdef = struct.pack(">I4sH", 10 + len(entries), b"cdef", bands) + entries
            end = marker + size
            encoded = encoded[:end] + cdef + encoded[end:]
            encoded = encoded[:marker] + struct.pack(">I", size + len(cdef)) + encoded[marker + 4:]
            path.write_bytes(encoded)
        if name in nodata_cases or name == "owned_extras":
            uuid = bytes.fromhex("63755261737465729d7b47118a5e2101")
            metadata = struct.pack("<8sIIIIdII", b"CURASTR1", 1, 1 if dtype == "uint8" else 2, bands,
                                   int(name != "owned_extras"), 0.0, 0, 0)
            metadata += b"".join(struct.pack(
                "<IIIIdId", 7 if band == 3 else 2 + band,
                int(name == "owned_extras" and band == 3), 0, 0, 0.0, 0, 0.0)
                for band in range(bands))
            with path.open("ab") as output_file:
                output_file.write(struct.pack(">I4s", 24 + len(metadata), b"uuid") + uuid + metadata)
        if name == "pam":
            Path(str(path) + ".aux.xml").write_text('<PAMDataset><PAMRasterBand band="1"><NoDataValue>0</NoDataValue></PAMRasterBand></PAMDataset>\n')
        if name == "external":
            side = gdal.GetDriverByName("GTiff").Create(str(path) + ".msk", 32, 16, 1, gdal.GDT_Byte)
            values = np.full((16, 32), 255, dtype="uint8")
            values[0, :4] = [128, 0, 255, 0]
            side.GetRasterBand(1).WriteArray(values)
            side.SetMetadata({f"INTERNAL_MASK_FLAGS_{i + 1}": "2" for i in range(bands)})
            side = None
        facts[name] = reference(path, name, nodata=0 if name in nodata_cases else None)
        if name in nodata_cases:
            facts[name]["physical_nodata"] = [0.0] * bands
        if name == "owned_extras":
            facts[name]["owned_extra_samples"] = [None, None, None, 0]
        facts[name]["mask_refusal"] = name in {"alpha", "external", "pam", "owned_extras"}
        facts[name]["creation_options"] = creation
        if dtype == "uint16" and not facts[name]["resolutions"]:
            raise RuntimeError("GDAL exposed no codestream reduction for the reduction fixture")

    from osgeo import osr
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(32610)
    for variant in ["geo", "nodata", "alpha", "mask", "tuple", "opaque"]:
        name = "geojp2_" + variant
        tiff_path = output / (name + ".tif")
        embedded = gdal.GetDriverByName("GTiff").Create(str(tiff_path), 1, 1, 1, gdal.GDT_Byte)
        embedded.SetGeoTransform([500000, 10, 0, 4100000, 0, -10])
        embedded.SetProjection(crs.ExportToWkt())
        embedded.GetRasterBand(1).WriteRaster(0, 0, 1, 1, b"\x00")
        if variant == "nodata":
            embedded.GetRasterBand(1).SetNoDataValue(7)
        elif variant == "alpha":
            embedded.GetRasterBand(1).SetColorInterpretation(gdal.GCI_AlphaBand)
        elif variant == "mask":
            gdal.SetConfigOption("GDAL_TIFF_INTERNAL_MASK", "YES")
            try:
                embedded.CreateMaskBand(gdal.GMF_PER_DATASET)
                embedded.GetRasterBand(1).GetMaskBand().Fill(0)
            finally:
                gdal.SetConfigOption("GDAL_TIFF_INTERNAL_MASK", None)
        elif variant == "tuple":
            embedded.SetMetadataItem("NODATA_VALUES", "7")
        elif variant == "opaque":
            embedded.SetMetadata(["<UnknownValidity/>"], "xml:opaque")
        embedded = None
        payload = bytes.fromhex("b14bf8bd083d4b43a5ae8cd7d5a6ce03") + tiff_path.read_bytes()
        path = output / (name + ".jp2")
        path.write_bytes((output / "allvalid_u8.jp2").read_bytes()
                         + struct.pack(">I4s", 8 + len(payload), b"uuid") + payload)
        facts[name] = reference(path, name)
        facts[name]["embedded_geotiff"] = record(tiff_path, "image/tiff")
        embedded_reference = gdal.OpenEx(str(tiff_path), gdal.OF_RASTER, allowed_drivers=["GTiff"])
        if embedded_reference is None:
            raise RuntimeError(f"independent embedded GeoTIFF open failed: {tiff_path}")
        facts[name]["embedded_geotiff_nodata"] = embedded_reference.GetRasterBand(1).GetNoDataValue()
        embedded_reference = None
        facts[name]["mask_refusal"] = variant == "opaque"

    gml = ('<gml:FeatureCollection xmlns:gml="http://www.opengis.net/gml">'
           '<gml:RectifiedGrid dimension="2"><gml:limits><gml:GridEnvelope>'
           '<gml:low>0 0</gml:low><gml:high>31 15</gml:high></gml:GridEnvelope></gml:limits>'
           '<gml:origin><gml:Point srsName="urn:ogc:def:crs:EPSG::32631">'
           '<gml:pos>500005 4100005</gml:pos></gml:Point></gml:origin>'
           '<gml:offsetVector>10 0</gml:offsetVector><gml:offsetVector>0 -10</gml:offsetVector>'
           '<gml:sequenceRule order="+x-y">Linear</gml:sequenceRule></gml:RectifiedGrid>'
           '</gml:FeatureCollection>')
    for variant, xml in [
        ("grid", gml),
        ("asoc_grid", gml),
        ("nil", gml.replace('<gml:FeatureCollection ',
                            '<gml:FeatureCollection xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:nil="true" ')),
        ("alpha", gml.replace('</gml:FeatureCollection>',
                              '<gml:rangeType><gml:field name="alpha"/></gml:rangeType></gml:FeatureCollection>')),
        ("unknown", gml.replace('</gml:FeatureCollection>',
                                '<v:mask xmlns:v="urn:unknown" required="true"/></gml:FeatureCollection>')),
    ]:
        name = "gml_" + variant
        encoded = xml.encode()
        encoded = struct.pack(">I4s", 8 + len(encoded), b"xml ") + encoded
        if variant == "asoc_grid":
            for label in (b"gml.root-instance", b"gml.data"):
                payload = struct.pack(">I4s", 8 + len(label), b"lbl ") + label + encoded
                encoded = struct.pack(">I4s", 8 + len(payload), b"asoc") + payload
        path = output / (name + ".jp2")
        path.write_bytes((output / "allvalid_u8.jp2").read_bytes() + encoded)
        facts[name] = reference(path, name)
        facts[name]["gml_validity_profile"] = variant
        facts[name]["mask_refusal"] = variant not in ("grid", "asoc_grid")
        facts[name]["native_grid"] = {
            "authority": "declared grid input model",
            "transform": [500005 - 0.5 * 10, 10, 0, 4100005 - 0.5 * -10, 0, -10],
            "epsg": 32631,
        }
        if variant == "asoc_grid":
            observed = gdal.OpenEx(str(path), gdal.OF_RASTER, allowed_drivers=["JP2OpenJPEG"])
            transform, crs = observed.GetGeoTransform(can_return_null=True), observed.GetSpatialRef()
            if transform is None or crs is None or crs.GetAuthorityCode(None) is None:
                raise RuntimeError("canonical GML positive has no independent georeference")
            if facts[name]["flags"] != [gdal.GMF_ALL_VALID] * observed.RasterCount:
                raise RuntimeError("canonical GML positive is not independently all-valid")
            facts[name]["native_grid"] = {
                "authority": "GDAL " + gdal.VersionInfo("RELEASE_NAME") + " JP2OpenJPEG",
                "transform": list(transform), "epsg": int(crs.GetAuthorityCode(None)),
            }
            observed = None

    safe_source = gdal.GetDriverByName("MEM").Create("", 12, 6, 1, gdal.GDT_UInt16)
    safe_values = (np.arange(72, dtype=np.uint16).reshape(6, 12) + 10)
    safe_values[0, :4] = [0, 7, 19, 65535]
    safe_source.GetRasterBand(1).WriteArray(safe_values)
    safe_path = output / "safe_band.jp2"
    gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
    create_copy(driver, safe_path, safe_source, [*options, "CODEC=JP2"])
    safe_cases = [("safe_absent", None), ("safe_zero", 0), ("safe_finite", 7)]
    safe_cases += [(name + "_tiled", nodata) for name, nodata in safe_cases]
    for name, nodata in safe_cases:
        root = output / (name + ".SAFE")
        images = root / "GRANULE/G/IMG_DATA"
        images.mkdir(parents=True, exist_ok=True)
        tiled = name.endswith("_tiled")
        shutil.copyfile(output / "allvalid_u16.jp2" if tiled else safe_path, images / "T_B02.jp2")
        tile_metadata = root / "GRANULE/G/MTD_TL.xml"
        if tiled:
            granule = ET.parse(SAFE_SEED / "GRANULE/G/MTD_TL.xml")
            height, width = facts["allvalid_u16"]["shape"][1:]
            for size in granule.iter("Size"):
                resolution = int(size.attrib["resolution"])
                size.find("NROWS").text = str((height * 10 + resolution - 1) // resolution)
                size.find("NCOLS").text = str((width * 10 + resolution - 1) // resolution)
            tile_metadata.write_text(XML_DECLARATION_AND_HEADER +
                ET.tostring(granule.getroot(), encoding="unicode"), encoding="utf-8")
        else:
            shutil.copyfile(SAFE_SEED / "GRANULE/G/MTD_TL.xml", tile_metadata)
        product = ET.parse(SAFE_SEED / "MTD_MSIL1C.xml")
        for parent in product.iter():
            for child in list(parent):
                if child.tag == "Special_Values" and child.findtext("SPECIAL_VALUE_TEXT") == "NODATA":
                    if nodata is None:
                        parent.remove(child)
                    else:
                        child.find("SPECIAL_VALUE_INDEX").text = str(nodata)
        product.write(root / "MTD_MSIL1C.xml", encoding="UTF-8", xml_declaration=True)
        facts[name] = reference(images / "T_B02.jp2", name, nodata=nodata)
        facts[name]["product"] = root.name
        facts[name]["saturated"] = 65535
        if tiled:
            facts[name]["creation_options"] = [*options, "CODEC=JP2", "BLOCKXSIZE=128", "BLOCKYSIZE=128"]

    (output / "oracles.json").write_text(json.dumps(facts, indent=2) + "\n")
    native = [
        "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
        "// SPDX-License-Identifier: Apache-2.0", "",
        "// Generated by scripts/generate_jpeg2000_mask_fixtures.py.",
        "const MASK_CASES: &[MaskCase] = &[",
    ]
    for name, fact in facts.items():
        if fact.get("mask_refusal", False):
            continue
        product = 'Some("' + fact['product'] + '")' if 'product' in fact else 'None'
        bands, height, width = fact['shape']
        records = [(0, fact)] + [(row['discard_levels'], row) for row in fact['resolutions']]
        for discard, row in records:
            rb, rh, rw = row['shape']
            nodata = fact['nodata'][0]
            value = 'None' if nodata is None else f'Some({float(nodata)!r})'
            native.append(
                f'    MaskCase {{ path: "{fact["path"]}", product: {product}, '
                f'width: {width}, height: {height}, bands: {bands}, discard: {discard}, '
                f'selected_width: {rw}, selected_height: {rh}, '
                f'dtype: NativeSampleType::{"U8" if fact["dtype"] == "uint8" else "U16"}, '
                f'nodata: {value}, '
                f'pixels: include_bytes!("{row["pixels"]["path"]}"), '
                f'masks: include_bytes!("{row["masks"]["path"]}"), }},')
    native.extend([
        "];", "",
    ])
    (output / "native.rs").write_text("\n".join(native))
    script = file_record("../../../scripts/" + SCRIPT.name, sha256(SCRIPT), "text/x-python")
    license_record = file_record("../../../LICENSE", sha256(ROOT / "LICENSE"), "text/plain")
    seed_generator = file_record("../../../scripts/generate_sentinel2_safe_fixtures.py",
        sha256(ROOT / "scripts/generate_sentinel2_safe_fixtures.py"), "text/x-python")
    seeds = [file_record("../sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE/" + suffix, sha256(SAFE_SEED / suffix), "application/xml") for suffix in ["MTD_MSIL1C.xml", "GRANULE/G/MTD_TL.xml"]]
    for name, fact in facts.items():
        bands, height, width = fact["shape"]
        is_safe = "product" in fact
        inputs = [script, record(output / "oracles.json", "application/json"), fact["masks"], *seeds]
        if "embedded_geotiff" in fact:
            inputs.append(fact["embedded_geotiff"])
        for resolution in fact["resolutions"]:
            inputs.extend([resolution["pixels"], resolution["masks"]])
        if is_safe:
            root = output / fact["product"]
            inputs.append(seed_generator)
            inputs.extend(record(root / suffix, "application/xml") for suffix in ["MTD_MSIL1C.xml", "GRANULE/G/MTD_TL.xml"])
        else:
            inputs.extend(record(path) for path in output.glob(Path(fact["path"]).name + ".*"))
        image_structure = structure(width=width, height=height, components=bands, dtype=fact["dtype"], sample_bits=8 if fact["dtype"] == "uint8" else 16, levels=3, block=(128, 128) if name.endswith("_tiled") or (not is_safe and (fact["dtype"] == "uint16" or name == "raw_u8_c4")) else None, compression="jpeg2000-reversible", metadata={"nodata": fact["nodata"], "mask_flags": fact["flags"], "safe_product": fact.get("product")})
        image_structure["container"] = "j2k" if fact["path"].endswith(".j2k") else "jp2"
        refused = fact.get("mask_refusal", False)
        rows.append({
            "id": "jpeg2000-mask." + name,
            "artifact": record(output / fact["path"], "image/j2c" if fact["path"].endswith(".j2k") else "image/jp2"),
            "source": {"id": "synthetic-" + name, "file": script,
                       "provenance": {"kind": "first-party", "origin": "scripts/" + SCRIPT.name, "revision": "jpeg2000-mask-generator-1.0.0", "retrieved_on": "2026-11-13", "description": "Deterministic raw samples; SAFE XML derives from the pinned synthetic product, without schema-conformance claims."},
                       "license": {"name": "Apache-2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0", "record": license_record, "redistribution": "allowed", "required_notice": None}},
            "recipe": {"kind": "generation", "id": "jpeg2000-mask-gdal", "version": "1.0.0", "seed": 0, "tool": {"name": "GDAL JP2OpenJPEG", "version": "3.8.4"}, "command": ["python", "-m", "scripts.generate_jpeg2000_mask_fixtures"], "options": {"case": name, "creation_options": fact.get("creation_options", [*options, "CODEC=JP2"]), "owned_nodata_uuid": name in nodata_cases}, "inputs": inputs},
            "structure": image_structure,
            "oracle": {"producer": {"name": "GDAL JP2OpenJPEG and MEM nodata masks", "version": "3.8.4"}, "driver": {"required": "JP2OpenJPEG", "observed": "JP2OpenJPEG"}, "options": {"mask_layout": "CHW uint8", "pixels_layout": "BIP little-endian", "declared_nodata": "SAFE or owned UUID declaration applied to independently decoded MEM band; absence remains absent", "refusal_authority": "dataset-mask-contract.md; reference accepts these masks"}, "pixels": fact["pixels"], "status": None, "expected_error": {"category": "unsupported", "code": "2", "message_contains": "unsupported"} if refused else None},
            "expectation": {"support_classification": "explicit-rejection" if refused else "required", "outcome": "failure" if refused else "success", "failure_phase": ("open" if name == "alpha" else "plan") if refused else None, "destination_mutation": "must-remain-unchanged" if refused else "expected-output"},
        })
    (output / "SOURCE_MANIFEST.json").write_text(json.dumps({"$schema": "https://curaster.local/schemas/fixture-oracle-manifest-v1.json", "manifest_type": "curaster-fixture-oracle-manifest", "schema_version": 1, "fixtures": rows}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        with tempfile.TemporaryDirectory(prefix="jpeg2000-masks-") as temporary:
            candidate = Path(temporary)
            generate(candidate)
            expected = {p.relative_to(DEST): p.read_bytes() for p in DEST.rglob("*") if p.is_file() and p.name != "README.md"}
            actual = {p.relative_to(candidate): p.read_bytes() for p in candidate.rglob("*") if p.is_file()}
            if expected != actual:
                changed = sorted(set(expected) ^ set(actual) | {p for p in expected.keys() & actual.keys() if expected[p] != actual[p]})
                raise RuntimeError(f"JP2/SAFE fixture regeneration differs: {changed}")
    else:
        generate(DEST)
    print("JP2/SAFE mask fixtures: verified" if args.check else "JP2/SAFE mask fixtures: generated")


if __name__ == "__main__":
    main()
