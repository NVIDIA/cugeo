#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify Sentinel-2 SAFE bands and subdatasets on a CUDA device.

For each selected stored asset, GDAL 3.8.4 JP2OpenJPEG supplies dimensions,
sample type and embedded geometry; GDAL's selected-resolution SAFE tile grid
supplies geometry when the component has none. Product XML establishes the
physical band's source-offset state/value and product-wide applicability;
GDAL's native-resolution SAFE metadata must agree, including absent offset
tags and the literal Not applicable. The external quantification key is
QUANTIFICATION_VALUE for L1C and BOA_QUANTIFICATION_VALUE for L2A. Absent and
Not applicable offsets have no conversion. Numeric A and finite positive Q establish
the joint pair (1/Q, A/Q) only when both coefficients are finite. Missing
required independent comparison evidence prevents success.
L1B authenticates the pinned external packet, compares original granule XML
and GDAL's physical-band catalog, and preserves absent map/calibration fields.
Footprint GCPs remain outside the map geometry interface.
With --corpus-manifest, L1C and L2A authenticate their complete pinned SAFE inventories.
It reads full, windowed, and reduced-resolution views into
caller-owned CuPy arrays on a non-default stream and compares the samples with
GDAL JP2OpenJPEG reads of the component JP2. Metadata comparison uses the
pinned GDAL Python bindings.
With --subdatasets, an authenticated complete L1C or L2A product is required.
Rasterio 1.4.4 built against GDAL 3.8.4 supplies the independent grouped view.
With --assets, the same reference reads each qualified auxiliary JP2 directly.
The command exits nonzero on the first mismatch.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import importlib.metadata
import json
import math
import os
import pathlib
import platform
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
from osgeo import gdal, osr

import cugeo.raster
from cugeo.raster.io.sentinel2 import Sentinel2Product
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from scripts import product_fixture_acquisition as acquisition
sys.path.pop(0)


DEFAULT_BANDS = {
    "L1C": ("B02:10", "B05:20", "B8A:20", "B01:60", "B10:60"),
    "L2A": ("B02:10", "B05:20", "B8A:20", "B01:60"),
}
BAND_NAMES = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12")
NATIVE_RESOLUTIONS = dict(zip(BAND_NAMES, (60, 10, 10, 10, 20, 20, 20, 10, 20, 60, 60, 20, 20)))
DEFAULT_BANDS["L1B"] = tuple(f"{name}:{NATIVE_RESOLUTIONS[name]}" for name in BAND_NAMES)
L1C_CORPUS_INPUT = "sentinel2.l1c-s2a-t18twl-20260918-n0512"
L1B_INPUT = "sentinel2.l1b-s2b-d06-20260915-n0512"
L2A_INPUT = "sentinel2.l2a-s2a-t18twl-20260918-n0512"
PRODUCT_SPECIFICATION = "https://sentiwiki.copernicus.eu/web/s2-documents"
GROUP_SELECTORS = {"10m": 1, "20m": 2, "60m": 3, "TCI": 4}


class QualificationError(RuntimeError):
    def __init__(self, message, *, report=None):
        super().__init__(message)
        self.report = report


class UnavailableReference(QualificationError):
    pass


class OptionalResourceUnavailable(QualificationError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise QualificationError(message)


def parse_band(value: str) -> tuple[str, int | None]:
    name, separator, metres = value.partition(":")
    if name not in BAND_NAMES:
        raise argparse.ArgumentTypeError(f"unknown spectral band: {name}")
    if not separator:
        return name, None
    if not metres.isascii() or not metres.isdecimal() or not 1 <= int(metres) <= 4294967295:
        raise argparse.ArgumentTypeError("stored resolution must be an integer in [1, 4294967295]")
    return name, int(metres)


def select_bands(product, requests=None):
    """Resolve ordered requests to exact, present catalog descriptors.

    A name without a resolution must identify exactly one referenced asset,
    including references whose files are missing.
    """
    if requests is None:
        requests = [parse_band(value) for value in DEFAULT_BANDS[product.level]]
    selected = []
    for name, resolution in requests:
        matches = [
            band for band in product.bands
            if band.name == name
            and (resolution is None or band.resolution_metres == resolution)
        ]
        identity = name if resolution is None else f"{name}:{resolution}"
        require(len(matches) == 1, f"{identity}: selection must identify exactly one catalogued asset")
        band = matches[0]
        require(band.present, f"{identity}: referenced asset is unavailable")
        selected.append(band)
    require(bool(selected), "no bands selected for qualification")
    return selected


def open_selected_band(product, band):
    return product.open_band(band.name, resolution_metres=band.resolution_metres)


def component_path(product, band, authentication=None):
    path = pathlib.Path(product.path) / band.path
    if product.level == "L1B":
        require(authentication is not None, "L1B component requires authenticated identity")
        members = authentication["materialized_product"]["required_members"]
        matches = [member for member in members
                   if member["id"].startswith("IMG_DATA/")
                   and member["id"].endswith(f"_{band.name}.jp2")]
        require(len(matches) == 1, "authenticated physical band is absent or nonunique")
        expected = pathlib.Path(matches[0]["path"])
        require(path == expected, "native component differs from authenticated physical band")
        return expected
    if authentication is not None:
        members = authentication["materialized_product"]["required_members"]
        require(any(path == pathlib.Path(member["path"]) for member in members),
                "native component is outside the authenticated SAFE inventory")
    return path


def source_record(product, band, authentication=None) -> dict:
    path = component_path(product, band, authentication)
    return {
        "band": band.name,
        "resolution_metres": band.resolution_metres,
        "jp2": {"path": str(path), "sha256": sha256(path)},
    }


@contextmanager
def retain_bands_and_close_catalog(product, bands, authentication=None):
    with ExitStack() as owners:
        readers = [
            (
                owners.enter_context(open_selected_band(product, band)),
                component_path(product, band, authentication),
            )
            for band in bands
        ]
        product.close()
        yield readers


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def product_xml(product):
    root = pathlib.Path(product.path)
    if product.level != "L1B":
        return root / f"MTD_MSI{product.level}.xml"
    matches = list(root.glob("*_MTD_L1B_GR_*.xml"))
    require(len(matches) == 1, "one original L1B granule XML is required")
    return matches[0]


def gdal_subdataset(product, resolution: int) -> str:
    metadata = product_xml(product)
    subdataset = f"SENTINEL2_{product.level}:{metadata}:{resolution}m"
    if product.level == "L1B":
        return subdataset
    catalog = open_reference(gdal.Open, metadata)
    matches = []
    for name, _ in catalog.GetSubDatasets():
        selection, _, crs = name.rpartition(":")
        if selection == subdataset and crs.startswith("EPSG_"):
            matches.append(name)
    if len(matches) != 1:
        raise UnavailableReference(f"GDAL lists {len(matches)} grids for {subdataset}")
    return matches[0]


def open_reference(opener, path, **options):
    try:
        dataset = opener(str(path), **options)
    except RuntimeError as error:
        raise UnavailableReference(f"GDAL could not open {path}") from error
    if dataset is None:
        raise UnavailableReference(f"GDAL could not open {path}")
    return dataset


def gdal_grid(product, resolution: int):
    subdataset = gdal_subdataset(product, resolution)
    return open_reference(gdal.Open, subdataset)


def gdal_band(product, name: str, resolution: int):
    dataset = gdal_grid(product, resolution)
    gdal_name = name if name == "B8A" else name.replace("B0", "B")
    for index in range(1, dataset.RasterCount + 1):
        if dataset.GetRasterBand(index).GetMetadataItem("BANDNAME") == gdal_name:
            return dataset, index
    raise UnavailableReference(f"GDAL {dataset.GetDescription()} has no band {gdal_name}")


def component_reference(path):
    require(gdal.VersionInfo("RELEASE_NAME") == "3.8.4", "GDAL 3.8.4 is required")
    return open_reference(
        gdal.OpenEx, path, allowed_drivers=["JP2OpenJPEG"],
        open_options=["GEOREF_SOURCES=INTERNAL"],
    )


def require_tile_grid_evidence(path, resolution: int) -> None:
    """Require complete selected-grid records before consuming GDAL geometry.

    This checks evidence presence only; GDAL interprets geometry and chooses
    duplicate records. A default transform does not prove a grid was supplied.
    """
    root = ET.parse(path).getroot()
    grid = root.find("{*}Geometric_Info/{*}Tile_Geocoding")
    if grid is None or not grid.findtext("{*}HORIZONTAL_CS_CODE"):
        raise UnavailableReference("tile CRS evidence is absent")
    for kind, fields in (("Size", ("NROWS", "NCOLS")),
                         ("Geoposition", ("ULX", "ULY", "XDIM", "YDIM"))):
        records = [element for element in grid.findall(f"{{*}}{kind}")
                   if int(element.get("resolution", "0")) == resolution]
        if not records:
            raise UnavailableReference(f"tile {kind} evidence for {resolution} m is absent")
        for record in records:
            for field in fields:
                value = record.findtext(f"{{*}}{field}")
                if value is None or not value.strip():
                    raise UnavailableReference(f"tile {kind}/{field} evidence is absent")
                if not math.isfinite(float(value)):
                    raise UnavailableReference(f"tile {kind}/{field} evidence is nonfinite")


def source_radiometry_evidence(product, band) -> dict:
    """Read only product-wide calibration evidence for the selected physical band.

    PSD 15.0 tables 97 and 101 scope quantification and special codes to
    Product_Image_Characteristics and radiometric offsets to physical band ID,
    independently of the stored grid. This checks applicability, not admission.
    """
    path = pathlib.Path(product.path) / f"MTD_MSI{product.level}.xml"
    root = ET.parse(path).getroot()
    characteristics = root.find("{*}General_Info/{*}Product_Image_Characteristics")
    if characteristics is None:
        raise UnavailableReference("product-wide radiometry evidence is absent")
    references = {
        element.text for tag in ("IMAGE_FILE", "IMAGE_FILE_2A", "IMAGE_ID_2A")
        for element in root.findall(f"{{*}}General_Info/{{*}}Product_Info/"
                                     f"{{*}}Product_Organisation/{{*}}Granule_List/"
                                     f"{{*}}Granule/{{*}}{tag}")
    }
    if band.path not in references and band.path.removesuffix(".jp2") not in references:
        raise UnavailableReference("selected component lacks product reference evidence")
    quantification_key = "QUANTIFICATION_VALUE" if product.level == "L1C" else "BOA_QUANTIFICATION_VALUE"
    quantification_path = (
        "{*}QUANTIFICATION_VALUE" if product.level == "L1C" else
        "{*}QUANTIFICATION_VALUES_LIST/{*}BOA_QUANTIFICATION_VALUE"
    )
    quantifications = characteristics.findall(quantification_path)
    if product.level == "L2A":
        quantifications += characteristics.findall("{*}Quantification_Values_List/{*}BOA_QUANTIFICATION_VALUE")
    if not quantifications:
        raise UnavailableReference(f"product-wide {quantification_key} evidence is absent")
    if any(not element.text or not element.text.strip() for element in quantifications):
        raise UnavailableReference(f"product-wide {quantification_key} value is absent")
    values = {float(element.text) for element in quantifications}
    require(len(values) == 1, "conflicting product-wide quantification evidence")
    quantification = values.pop()
    offset_key = "RADIO_ADD_OFFSET" if product.level == "L1C" else "BOA_ADD_OFFSET"
    offset_list = "Radiometric_Offset_List" if product.level == "L1C" else "BOA_ADD_OFFSET_VALUES_LIST"
    offsets = [
        element for element in characteristics.findall(f"{{*}}{offset_list}/{{*}}{offset_key}")
        if int(element.get("band_id", "-1")) == BAND_NAMES.index(band.name)
    ]
    require(len(offsets) <= 1, "physical-band source offset evidence is nonunique")
    value = "".join(offsets[0].itertext()).strip(" \t\r\n") if offsets else None
    if value == "":
        raise UnavailableReference("physical-band source offset value is absent")
    state = "ABSENT" if value is None else "NOT_APPLICABLE" if value == "Not applicable" else "NUMERIC"
    add_offset = float(value) if state == "NUMERIC" else None
    require(math.isfinite(quantification) and quantification > 0, "invalid source quantification")
    require(add_offset is None or math.isfinite(add_offset), "invalid source offset")
    special = {}
    for element in characteristics.findall("{*}Special_Values"):
        name = element.findtext("{*}SPECIAL_VALUE_TEXT")
        value = element.findtext("{*}SPECIAL_VALUE_INDEX")
        if name in ("NODATA", "SATURATED"):
            require(name not in special, f"duplicate source special value {name}")
            special[name] = value
    if any(special.get(name) is None for name in ("NODATA", "SATURATED")):
        raise UnavailableReference("product-wide special-value evidence is absent")
    return {
        "path": str(path), "sha256": sha256(path),
        "scope": "General_Info/Product_Image_Characteristics",
        "band_id": BAND_NAMES.index(band.name),
        "specification": PRODUCT_SPECIFICATION,
        "specification_sections": "PSD 15.0 tables 97 and 101",
        "quantification": quantification, "source_offset_state": state, "add_offset": add_offset,
        "nodata": float(special["NODATA"]), "saturated": float(special["SATURATED"]),
    }


def compare_l1b_metadata(product, reader, band, component, facts):
    path = product_xml(product)
    root = ET.parse(path).getroot()
    require(
        root.tag.endswith("}Level-1B_Granule_ID"), "L1B granule XML meaning differs"
    )
    source = {}
    for key in ("GRANULE_ID", "DATASTRIP_ID", "DETECTOR_ID", "SENSING_TIME"):
        source[key] = root.findtext(f"{{*}}General_Info/{{*}}{key}", "").strip()
    geometric = "{*}Geometric_Info"
    footprint = f"{geometric}/{{*}}Granule_Footprint"
    source["EXT_POS_LIST"] = root.findtext(
        f"{footprint}/{{*}}Granule_Footprint/{{*}}Footprint/{{*}}EXT_POS_LIST", ""
    ).strip()
    for key in ("RASTER_CS_TYPE", "PIXEL_ORIGIN"):
        source[key] = root.findtext(f"{footprint}/{{*}}{key}", "").strip()
    for kind in ("Incidence", "Solar"):
        for angle in ("ZENITH_ANGLE", "AZIMUTH_ANGLE"):
            source[f"{kind.upper()}_ANGLES_{angle}"] = root.findtext(
                f"{geometric}/{{*}}Granule_Position/{{*}}Geometric_Header/{{*}}{kind}_Angles/{{*}}{angle}",
                "",
            ).strip()
    require(all(source.values()), "L1B source evidence is incomplete")
    source["PROCESSING_BASELINE"] = source["GRANULE_ID"].rsplit("_N", 1)[-1]
    require(
        dict(product.source_metadata) == source,
        "native source identity/text differs from XML",
    )
    require(
        product.processing_baseline == source["PROCESSING_BASELINE"],
        "source baseline differs",
    )
    require(
        all(reader.tags().get(key) == value for key, value in source.items()),
        "reader source text differs",
    )
    sizes = root.findall(
        f"{geometric}/{{*}}Granule_Dimensions/{{*}}Size[@resolution='{band.resolution_metres}']"
    )
    require(len(sizes) == 1, "independent L1B dimension record is absent or nonunique")
    dimensions = [int(sizes[0].findtext(f"{{*}}{key}")) for key in ("NCOLS", "NROWS")]
    require(
        dimensions == facts["size"], "component dimensions differ from original XML"
    )
    reference, index = gdal_band(product, band.name, band.resolution_metres)
    require(
        dimensions == [reference.RasterXSize, reference.RasterYSize],
        "GDAL L1B dimensions differ from XML",
    )
    metadata = reference.GetMetadata()
    for key in ("GRANULE_ID", "DATASTRIP_ID", "DETECTOR_ID", "SENSING_TIME"):
        require(
            metadata.get(key) == source[key], f"GDAL {key} differs from original XML"
        )
    for kind in ("INCIDENCE", "SOLAR"):
        for angle in ("ZENITH_ANGLE", "AZIMUTH_ANGLE"):
            require(
                metadata.get(f"{kind}_{angle}") == source[f"{kind}_ANGLES_{angle}"],
                "GDAL source angle differs",
            )
    require(
        component.GetRasterBand(1).GetMetadataItem("NBITS", "IMAGE_STRUCTURE") == "13",
        "component precision is not 13 bits",
    )
    info = reader.metadata.images[0].band_info[0]
    require(
        info.bits_per_sample == 13, "native precision differs from original component"
    )
    require(
        product.crs is None and reader.crs is None
        and reader.metadata.georeference.transform is None,
        "absent map geometry was invented",
    )
    require(
        reader.transform == cugeo.raster.Affine.identity(),
        "ordinary absent-transform presentation differs",
    )
    for dataset in (component, reference):
        require(
            dataset.GetGeoTransform(can_return_null=True) is None
            and not dataset.GetProjection(),
            "reference has unexpected map geometry",
        )
    require(component.GetGCPCount() == 0, "component contains unexpected GCPs")
    require(
        source["RASTER_CS_TYPE"] == "POINT" and source["PIXEL_ORIGIN"] == "1",
        "source interpretation differs",
    )
    require(
        reader.metadata.georeference.pixel_interpretation == "point",
        "native POINT interpretation differs",
    )
    forbidden = {
        "QUANTIFICATION_VALUE",
        "BOA_QUANTIFICATION_VALUE",
        "RADIO_ADD_OFFSET",
        "BOA_ADD_OFFSET",
        "PHYSICAL_GAINS",
        "Special_Values",
        "HORIZONTAL_CS_CODE",
        "Geoposition",
    }
    require(
        not any(element.tag.rsplit("}", 1)[-1] in forbidden for element in root.iter()),
        "XML contains unexpected map/calibration evidence",
    )
    radiometry = reader.radiometry
    require(
        radiometry is not None
        and radiometry.quantification is None
        and radiometry.conversion is None,
        "absent L1B calibration was invented",
    )
    require(
        radiometry.level == "L1B"
        and radiometry.baseline == source["PROCESSING_BASELINE"],
        "band source level/baseline differs",
    )
    require(
        radiometry.source_offset.state.name == "ABSENT"
        and radiometry.source_offset.value is None,
        "absent source offset was invented",
    )
    require(dict(radiometry.source_metadata) == source, "band source identity differs")
    require(
        reader.nodata is None and radiometry.saturated is None,
        "absent special codes were invented",
    )
    require(
        reader.scales == (1.0,) and reader.offsets == (0.0,),
        "raw DN convenience defaults differ",
    )
    require(
        info.scale is None and info.offset is None,
        "lower-level conversion was invented",
    )
    tags = reader.tags(1)
    require(
        not (forbidden | {"SPECIAL_VALUE_NODATA", "SPECIAL_VALUE_SATURATED"})
        & tags.keys(),
        "calibration tags were invented",
    )
    require(
        not (forbidden | {"SPECIAL_VALUE_NODATA", "SPECIAL_VALUE_SATURATED"})
        & metadata.keys(),
        "GDAL source calibration differs",
    )
    facts.update(
        precision=13,
        epsg=None,
        geotransform=None,
        quantification=None,
        add_offset=None,
        source_offset_state="ABSENT",
        conversion=None,
        nodata=None,
        saturated=None,
    )
    facts["surfaces"]["l1b"].update(
        xml={"path": str(path), "sha256": sha256(path)},
        source_metadata=source,
        dimensions=dimensions,
        catalog=reference.GetDescription(),
        gdal_band_index=index,
        footprint_gcps={
            "count": reference.GetGCPCount(),
            "boundary": "outside public map geometry interface",
        },
        interpretation="point",
    )
    reference = None


def compare_metadata(product, reader, band, authentication=None) -> dict:
    """Compare the exact stored asset and applicable physical-band radiometry.

    JP2OpenJPEG establishes dimensions/type and embedded geometry. Without
    embedded geometry, L1C/L2A require GDAL's selected stored-resolution grid.
    L1B compares original XML and physical-band catalog facts, including absent
    map/calibration fields and POINT interpretation. Product XML establishes
    L1C/L2A source-offset state/value and product-wide
    applicability; the native-resolution SAFE metadata must agree. Conversion
    uses the joint finite arithmetic model. Missing required comparison evidence
    raises UnavailableReference; errors carry each attempted surface's result.
    """
    require(gdal.VersionInfo("RELEASE_NAME") == "3.8.4", "GDAL 3.8.4 is required")
    facts = {
        "requested": {"band": band.name, "resolution_metres": band.resolution_metres},
        "status": "unavailable", "surfaces": {},
    }
    surface = "identity"
    component = grid = dataset = None
    try:
        tags = reader.tags(1)
        require(tags.get("BANDNAME") == band.name, "reader physical band differs from selection")
        require("RESOLUTION_METRES" in tags, "reader stored resolution is absent")
        require(int(tags["RESOLUTION_METRES"]) == band.resolution_metres,
                "reader stored resolution differs from selection")
        facts["surfaces"][surface] = {"status": "checked"}
        surface = "component"
        path = component_path(product, band, authentication)
        facts["surfaces"][surface] = {"path": str(path), "sha256": sha256(path), "driver": "JP2OpenJPEG"}
        component = component_reference(path)
        facts["size"] = [component.RasterXSize, component.RasterYSize]
        require(facts["size"] == [reader.width, reader.height], "selected component size differs")
        require(component.RasterCount == reader.count == 1, "selected component must be single-band")
        require(component.GetRasterBand(1).DataType == gdal.GDT_UInt16,
                "selected component must contain UInt16 samples")
        require(reader.dtypes == ("uint16",), "reader sample type differs")
        facts["surfaces"][surface]["status"] = "checked"
        if product.level == "L1B":
            surface = "l1b"
            facts["surfaces"][surface] = {}
            compare_l1b_metadata(product, reader, band, component, facts)
            facts["surfaces"][surface]["status"] = facts["status"] = "checked"
            return facts
        surface = "geometry"
        facts["surfaces"][surface] = {"source": str(path)}
        geometry = component
        transform = component.GetGeoTransform(can_return_null=True)
        projection = component.GetProjection()
        if transform is None or not projection:
            tile_path = pathlib.Path(product.path).joinpath(*pathlib.PurePosixPath(band.path).parts[:2], "MTD_TL.xml")
            facts["surfaces"][surface]["source"] = str(tile_path)
            facts["surfaces"][surface]["tile_metadata"] = {
                "path": str(tile_path), "sha256": sha256(tile_path),
                "resolution_metres": band.resolution_metres,
            }
            require_tile_grid_evidence(tile_path, band.resolution_metres)
            facts["surfaces"][surface]["source"] = str(product_xml(product))
            subdataset = gdal_subdataset(product, band.resolution_metres)
            facts["surfaces"][surface]["source"] = subdataset
            grid = open_reference(gdal.Open, subdataset)
            geometry = grid
            transform = grid.GetGeoTransform(can_return_null=True)
            projection = grid.GetProjection()
        facts["surfaces"][surface]["source"] = geometry.GetDescription()
        if transform is None or not projection:
            raise UnavailableReference("selected-resolution geometry evidence is absent")
        require([geometry.RasterXSize, geometry.RasterYSize] == facts["size"],
                "geometry reference dimensions differ from selected component")
        crs = osr.SpatialReference(wkt=projection)
        epsg = crs.GetAuthorityCode(None)
        if epsg is None:
            raise UnavailableReference("geometry reference has no EPSG evidence")
        facts.update(geotransform=list(transform), epsg=int(epsg))
        require(reader.metadata.georeference.transform is not None, "reader source transform is absent")
        require(reader.crs is not None, "reader CRS is absent")
        require(tuple(transform) == reader.transform.to_gdal(), "transform differs from selected-resolution GDAL geometry")
        require(int(epsg) == reader.crs.to_epsg(), "CRS differs from selected-resolution GDAL geometry")
        facts["surfaces"][surface]["status"] = "checked"
        surface = "radiometry"
        native = NATIVE_RESOLUTIONS[band.name]
        facts["surfaces"][surface] = {
            "source": str(product_xml(product)),
            "reference_pair": {"band": band.name, "resolution_metres": native},
        }
        evidence = source_radiometry_evidence(product, band)
        facts["surfaces"][surface]["applicability"] = evidence
        dataset, index = gdal_band(product, band.name, native)
        facts["surfaces"][surface]["source"] = dataset.GetDescription()
        metadata = dataset.GetMetadata()
        quantification_key = "QUANTIFICATION_VALUE" if product.level == "L1C" else "BOA_QUANTIFICATION_VALUE"
        offset_key = "RADIO_ADD_OFFSET" if product.level == "L1C" else "BOA_ADD_OFFSET"
        try:
            quantification = float(metadata[quantification_key])
            nodata = float(metadata["SPECIAL_VALUE_NODATA"])
            saturated = metadata["SPECIAL_VALUE_SATURATED"]
        except (KeyError, TypeError) as error:
            raise UnavailableReference(f"GDAL source metadata is incomplete: {error}") from error
        require(math.isfinite(quantification) and quantification > 0, f"invalid GDAL {quantification_key}")
        require(quantification == evidence["quantification"], "GDAL quantification differs from source")
        source_state = evidence["source_offset_state"]
        add_offset = evidence["add_offset"]
        gdal_offset = dataset.GetRasterBand(index).GetMetadata().get(offset_key)
        if source_state == "NUMERIC":
            require(gdal_offset is not None and float(gdal_offset) == add_offset,
                    "GDAL source offset differs from source")
        elif source_state == "NOT_APPLICABLE":
            require(gdal_offset == "Not applicable", "GDAL source literal differs from source")
        else:
            require(gdal_offset is None, "GDAL invents an absent source offset")
        facts.update(quantification=quantification, add_offset=add_offset,
                     source_offset_state=source_state, nodata=nodata, saturated=saturated)
        require("QUANTIFICATION_VALUE" in tags, "reader source quantification is absent")
        require(float(tags["QUANTIFICATION_VALUE"]) == quantification, "source quantification differs from GDAL")
        radiometry = reader.radiometry
        require(radiometry is not None, "reader radiometry is absent")
        require(radiometry.quantification == evidence["quantification"], "native source quantification differs")
        require(radiometry.source_offset.state.name == source_state, "native source offset state differs")
        require(radiometry.source_offset.value == add_offset, "native source offset value differs")
        if source_state == "NUMERIC":
            require(offset_key in tags and float(tags[offset_key]) == add_offset, "source numeric tag differs")
        elif source_state == "NOT_APPLICABLE":
            require(tags.get(offset_key) == "Not applicable", "source literal tag differs")
        else:
            require(offset_key not in tags, "absent source offset tag was invented")
        pair = None
        if add_offset is not None:
            coefficients = (1.0 / quantification, add_offset / quantification)
            if all(math.isfinite(value) for value in coefficients):
                pair = coefficients
        facts["conversion"] = None if pair is None else dict(zip(("scale", "offset"), pair))
        if pair is None:
            require(radiometry.conversion is None, "unavailable conversion was invented")
        else:
            require(radiometry.conversion is not None, "finite conversion is absent")
            require((radiometry.conversion.scale, radiometry.conversion.offset) == pair,
                    "conversion differs from source arithmetic")
        require(reader.scales == (1.0 if pair is None else pair[0],), "scale differs from conversion/default")
        require(reader.offsets == (0.0 if pair is None else pair[1],), "offset differs from conversion/default")
        band_info = reader.metadata.images[0].band_info[0]
        require((band_info.scale, band_info.offset) == ((None, None) if pair is None else pair),
                "lower-level conversion presence differs")
        require(band_info.nodata == facts["nodata"], "raw nodata differs from GDAL metadata")
        limits = np.iinfo(np.uint16)
        ordinary_nodata = facts["nodata"] if limits.min <= facts["nodata"] <= limits.max else None
        require(reader.nodata == ordinary_nodata, "nodata differs from dtype-range presentation")
        require(tags.get("SPECIAL_VALUE_SATURATED") == facts["saturated"], "saturated value differs from GDAL metadata")
        facts["surfaces"][surface]["status"] = "checked"
        facts["status"] = "checked"
        return facts
    except (QualificationError, KeyError, OSError, ValueError, TypeError, ET.ParseError, RuntimeError) as error:
        unavailable = isinstance(error, (UnavailableReference, OSError))
        status = "unavailable" if unavailable else "failed"
        facts["status"] = status
        facts["surfaces"].setdefault(surface, {}).update(status=status, error=str(error))
        kind = UnavailableReference if unavailable else QualificationError
        raise kind(str(error), report=facts) from error
    finally:
        component = grid = dataset = None


def device_read(
    reader, stream, shape, *, window=None, pad=0, dtype="uint16", memory_budget_bytes=None
):
    import cupy as cp
    height, width = shape
    with stream:
        storage = cp.full((height, width + pad), 0xABCD, dtype=dtype)
        out = storage[:, :width]
        _, receipt = reader.read(
            indexes=1,
            window=window,
            out=out,
            stream=stream,
            return_receipt=True,
            memory_budget_bytes=memory_budget_bytes,
        )
    stream.synchronize()
    host = storage.get()
    if pad:
        require(bool((host[:, width:] == 0xABCD).all()), "row padding was written")
    require(receipt.output_residency == "cuda-device", "read did not finish on the device")
    require(receipt.fallback is False, "read reported a fallback")
    if dtype == "uint16":
        require(receipt.hidden_copy_bytes == 0, "raw read reported hidden copies")
    require(receipt.decoded_pixel_host_round_trip_bytes == 0, "decoded pixels visited the host")
    return host[:, :width], receipt


def compare_pixels(actual, expected, label):
    require(
        isinstance(expected, np.ndarray), f"{label}: decoded reference is unavailable"
    )
    require(actual.size > 0 and expected.size > 0, f"{label}: empty pixel evidence")
    require(
        actual.shape == expected.shape and actual.dtype == expected.dtype,
        f"{label}: shape/type differs",
    )
    require(np.array_equal(actual, expected), f"{label}: samples differ from GDAL")
    return {
        "comparison": "exact",
        "pixels": int(actual.size),
        "shape": list(actual.shape),
    }


def receipt_facts(receipt) -> dict:
    return {
        name: getattr(receipt, name)
        for name in (
            "route",
            "codec",
            "source_window",
            "output_shape",
            "source_resolution_level",
            "resampling_executed",
            "storage_read_bytes",
            "hidden_copy_bytes",
            "decoded_pixel_host_round_trip_bytes",
            "wait_count",
            "total_time_ns",
        )
    }


def qualify_band(
    product, band, stream, authentication=None, *, conversion_memory_budget_bytes=None
) -> dict:
    import cupy as cp

    name = f"{band.name}:{band.resolution_metres}"
    reader = open_selected_band(product, band)
    path = component_path(product, band, authentication)
    record = source_record(product, band, authentication)
    with reader:
        record["gdal_metadata"] = compare_metadata(product, reader, band, authentication)
        jp2 = component_reference(path)
        width, height = reader.width, reader.height
        reads = {}

        full, receipt = device_read(reader, stream, (height, width), pad=24)
        reads["full"] = receipt_facts(receipt) | compare_pixels(
            full, jp2.GetRasterBand(1).ReadAsArray(), f"{name}: full"
        )

        window = cugeo.raster.windows.Window(width // 3 + 1, height // 5 + 3, width // 4 + 7, height // 3 + 5)
        x, y, w, h = window.flatten()
        roi, receipt = device_read(reader, stream, (h, w), window=window)
        reads["window"] = (
            receipt_facts(receipt)
            | {"window": list(window.flatten())}
            | compare_pixels(
                roi, jp2.GetRasterBand(1).ReadAsArray(x, y, w, h), f"{name}: window"
            )
        )

        overview_count = jp2.GetRasterBand(1).GetOverviewCount()
        require(overview_count > 0, f"{name}: GDAL reduction reference is unavailable")
        native_overviews = reader.metadata.images[0].overview_count
        record["reduction_reference"] = {
            "gdal_overviews": overview_count,
            "native_overviews": native_overviews,
            "scope": "GDAL-exposed codestream reductions",
            "unreferenced_native_levels": list(
                range(overview_count + 1, native_overviews + 1)
            ),
        }
        for level in range(1, overview_count + 1):
            overview = jp2.GetRasterBand(1).GetOverview(level - 1)
            reduced_shape = (overview.YSize, overview.XSize)
            reduced, receipt = device_read(
                reader, stream, reduced_shape, pad=24
            )
            require(
                receipt.source_resolution_level == level,
                f"{name}: reduced read did not use level {level}",
            )
            require(
                receipt.resampling_executed is False, f"{name}: reduced read resampled"
            )
            reads[f"reduced_level_{level}"] = receipt_facts(receipt) | compare_pixels(
                reduced, overview.ReadAsArray(), f"{name}: reduced level {level}"
            )

        reader.refresh()
        record["metadata_after_refresh"] = compare_metadata(product, reader, band, authentication)
        refreshed, receipt = device_read(reader, stream, (h, w), window=window, pad=24)
        reads["after_refresh"] = receipt_facts(receipt) | compare_pixels(
            refreshed,
            jp2.GetRasterBand(1).ReadAsArray(x, y, w, h),
            f"{name}: refreshed window",
        )

        clipped_x = width - w + 1
        clipped = cugeo.raster.windows.Window(clipped_x, y, w, h)
        clipped_pixels, receipt = device_read(reader, stream, (h, w - 1), window=clipped, pad=24)
        reads["clipped_window"] = receipt_facts(receipt) | compare_pixels(
            clipped_pixels, jp2.GetRasterBand(1).ReadAsArray(clipped_x, y, w - 1, h),
            f"{name}: clipped window",
        )

        floating, receipt = device_read(
            reader, stream, (h, w), window=window, pad=24, dtype="float32",
            memory_budget_bytes=conversion_memory_budget_bytes,
        )
        reads["float32_window"] = receipt_facts(receipt) | compare_pixels(
            floating, jp2.GetRasterBand(1).ReadAsArray(x, y, w, h, buf_type=gdal.GDT_Float32),
            f"{name}: float32 window",
        )

        with stream:
            destination = cp.full((h, w), 7, dtype=cp.uint16)
            bad_window = cugeo.raster.windows.Window(float("nan"), y, w, h)
            try:
                reader.read(indexes=1, window=bad_window, out=destination, stream=stream)
            except ValueError:
                pass
            else:
                raise QualificationError(f"{name}: nonfinite window was accepted")
            require(bool((destination.get() == 7).all()),
                    f"{name}: rejected nonfinite window was written")
        record["reads"] = reads
        overview = jp2 = None
    return record


def qualification_input_state(product_path, manifest):
    root = product_path.resolve(strict=True)
    if root.is_file():
        root = root.parent
    paths = (root, *root.rglob("*"), manifest.resolve(strict=True))
    facts = {}
    for path in paths:
        entry = path.lstat()
        facts[path] = (entry.st_dev, entry.st_ino, entry.st_size, entry.st_mtime_ns, entry.st_ctime_ns)
    return facts


def authenticate_product(product, manifest):
    require(manifest is not None, "corpus qualification requires --corpus-manifest")
    if not os.path.lexists(manifest):
        raise OptionalResourceUnavailable(
            f"missing optional corpus manifest: {manifest}"
        )
    contract = acquisition.load_contract()
    acquisition.validate_contract(contract)
    input_id = {"L1B": L1B_INPUT, "L1C": L1C_CORPUS_INPUT, "L2A": L2A_INPUT}.get(product.level)
    require(input_id is not None, "no corpus input is pinned for this product level")
    asset = acquisition.datasets_by_id(contract)[input_id]["assets"][0]
    receipt = acquisition.verify_asset(
        manifest.parent, {**asset, "path": manifest.name}
    )
    packet = receipt["materialized_product"]
    require(
        pathlib.Path(packet["product_root"]).resolve() == pathlib.Path(product.path),
        "authenticated packet is not the selected product",
    )
    if product.level == "L1B":
        require(packet["id"] == product.source_metadata["GRANULE_ID"],
                "authenticated granule identity differs")
    else:
        require(packet["inventory_records"] == len(packet["required_members"])
                and packet["inventory_payload_bytes"] == packet["verified_payload_bytes"],
                "the complete SAFE inventory must be verified")
    return receipt


def require_complete_comparisons(records, bands):
    require(bool(bands) and len(records) == len(bands), "incomplete band comparisons")
    require(
        [(r["band"], r["resolution_metres"]) for r in records]
        == [(b.name, b.resolution_metres) for b in bands],
        "compared band identities differ",
    )
    for record in records:
        levels = record["reduction_reference"]["gdal_overviews"]
        require(levels > 0, "no reduced-resolution evidence")
        modes = {"full", "window", "after_refresh", "clipped_window", "float32_window"} | {
            f"reduced_level_{level}" for level in range(1, levels + 1)
        }
        reads = record["reads"]
        require(modes <= reads.keys(), "incomplete read modes")
        require(
            all(
                read["comparison"] == "exact" and read["pixels"] > 0
                for read in reads.values()
            ),
            "empty or unchecked pixel comparisons",
        )


def group_reference():
    try:
        import rasterio
    except ImportError as error:
        raise OptionalResourceUnavailable(f"the Rasterio reference is unavailable: {error}") from error
    require((rasterio.__version__, rasterio.__gdal_version__) == ("1.4.4", "3.8.4"),
            "group qualification requires Rasterio 1.4.4 built against GDAL 3.8.4")
    return rasterio


def group_names(product, rasterio):
    xml = product_xml(product)
    with rasterio.open(xml) as reference:
        names = list(reference.subdatasets)
    require([name.rsplit(":", 2)[1] for name in names] == list(GROUP_SELECTORS),
            "the reference did not list the four expected compact SAFE groups")
    require(product.subdatasets == names, "native group discovery differs in names or order")
    return names


def compare_group_metadata(reader, reference):
    fields = ("shape", "indexes", "dtypes", "transform", "descriptions",
              "nodatavals", "scales", "offsets", "units")
    for field in fields:
        require(getattr(reader, field) == getattr(reference, field),
                f"{reader.name}: {field} differs from Rasterio")
    require(reader.crs.to_epsg() == reference.crs.to_epsg(), f"{reader.name}: CRS differs")
    require(tuple(c.name for c in reader.colorinterp) == tuple(c.name for c in reference.colorinterp),
            f"{reader.name}: color interpretation differs")
    for index in (0, *reference.indexes):
        require(reader.tags(index) == reference.tags(index),
                f"{reader.name}: tags differ at index {index}")


def native_group_ids(product, names):
    from cugeo.raster.io._safe_subdataset import _subdataset_id

    ids = []
    for index, name in enumerate(names):
        identifier, path = _subdataset_id(product._product, index)
        prefix, selector, epsg = name.rsplit(":", 2)
        driver, expected_path = prefix.split(":", 1)
        expected_level = {"SENTINEL2_L1C": 1, "SENTINEL2_L2A": 2}.get(driver)
        require((path, identifier.level, identifier.selector, identifier.epsg) ==
                (expected_path, expected_level, GROUP_SELECTORS[selector], int(epsg.removeprefix("EPSG_"))),
                f"{selector}: native typed discovery differs from the reference identity")
        ids.append((identifier, path))
    return ids


def qualify_group(name, native_id, count, stream, rasterio, pool):
    import cupy as cp
    from cugeo.raster.io._safe_subdataset import SafeSubdataset

    selector = name.rsplit(":", 2)[1]
    label = f"SAFE {selector}"
    with rasterio.open(name) as reference:
        require(reference.count == count, f"{label}: unexpected band count")
        width, height = reference.width, reference.height
        regions = ((width // 3 + 3, height // 4 + 1, 79, 61),
                   (width // 2 + 11, height // 2 + 9, 79, 61))
        expected = np.stack([reference.read(window=rasterio.windows.Window(*r)) for r in regions])
        require(expected.shape == (2, count, 61, 79), f"{label}: incomplete window reference")
        names = tuple(reference.tags(i).get("BANDNAME") for i in reference.indexes)
        selected = names.index("SCL") + 1 if "SCL" in names else count
        indexes = (selected, 1, selected, count)
        mapping = np.asarray(indexes) - 1
        require(not np.array_equal(expected[:, selected - 1], expected[:, 0]),
                f"{label}: band order control is indistinguishable")
        windows = [cugeo.raster.windows.Window(*region) for region in regions]
        with stream:
            with cugeo.raster.open(name) as reader:
                compare_group_metadata(reader, reference)
                full, full_receipt = reader.read(return_receipt=True, jpeg2000_pool=pool)
                window = reader.read(window=windows[0], jpeg2000_pool=pool)
                data = cp.full((2, len(indexes) + 1, 61, 79), 199, dtype=expected.dtype)
                view = data[:, :len(indexes)]
                received, receipt = reader.read_many(
                    windows, indexes=indexes, out=view, stream=stream, return_receipt=True, jpeg2000_pool=pool,
                )
                require(received is view, f"{label}: caller output identity changed")
                try:
                    reader.read_many(windows, indexes=(count + 1,), out=view[:, :1], stream=stream)
                except IndexError:
                    pass
                else:
                    raise QualificationError(f"{label}: out-of-range index was accepted")
            with SafeSubdataset._open_typed(name, *native_id) as typed:
                compare_group_metadata(typed, reference)
                typed_data = typed.read_many(windows, indexes=indexes, stream=stream, jpeg2000_pool=pool)
            typed_record = compare_pixels(typed_data.get(), expected[:, mapping], f"{label}: typed reopening")
            require(bool((data[:, -1].get() == 199).all()), f"{label}: batch padding changed")
            windows_record = compare_pixels(view.get(), expected[:, mapping], f"{label}: selected batch")
            require(receipt.request_count == 2 and receipt.requested_bytes == view.nbytes
                    and not receipt.fallback, f"{label}: selected batch receipt differs")
            require(full_receipt.request_count == 1 and full_receipt.requested_bytes == full.nbytes
                    and not full_receipt.fallback, f"{label}: full group receipt differs")
            full_records = [compare_pixels(full[index - 1].get(), reference.read(index), f"{label}: band {index}")
                            for index in reference.indexes]
            window_record = compare_pixels(window.get(), expected[0], f"{label}: full-band window")
            typed_data[0, 0, 0, 0] ^= 1
            require(int(typed_data[0, 2, 0, 0].get()) == int(expected[0, selected - 1, 0, 0]),
                    f"{label}: repeated channels alias in allocated output")
    return {"selector": selector, "count": count, "band_names": names, "indexes": indexes,
            "windows": regions, "full": full_records, "window": window_record,
            "selected_batch": windows_record, "typed_batch": typed_record,
            "receipt": {"requested_bytes": receipt.requested_bytes,
                        "conversion_bytes": receipt.conversion_bytes, "decode_count": receipt.decode_count}}


@contextmanager
def group_decoder_pool(cp):
    from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
    from cugeo.raster.io.jpeg2000 import _current_cuda_context

    context = _current_cuda_context()
    device = cp.cuda.runtime.getDevice()
    with ExitStack() as owners:
        native = owners.enter_context(MemoryResource.cuda_async_pool(
            cuda_context=context, device_ordinal=device, capacity_bytes=2 << 30,
            record_capacity=256,
        ))
        pinned = owners.enter_context(MemoryResource.cuda_async_pool(
            cuda_context=context, device_ordinal=device, capacity_bytes=64 << 20,
            record_capacity=128, residency="pinned-host",
        ))
        yield owners.enter_context(Jpeg2000Pool.create(
            context=context, device_resource=native, pinned_resource=pinned,
        ))


ASSET_RESOLUTIONS = {
    "TCI": (10, 20, 60),
    "SCL": (20, 60),
    "CLD": (20, 60),
    "SNW": (20, 60),
    "AOT": (20, 60),
    "WVP": (20, 60),
}


def asset_reference_inventory(product, tile_xml, authentication):
    root = pathlib.Path(product.path)
    product_document = ET.parse(product_xml(product))
    tile_document = ET.parse(tile_xml)
    references = {}

    def add_reference(kind, resolution, path):
        key = (kind, resolution)
        require(key not in references, f"original SAFE XML has duplicate auxiliary inventory for {kind}:{resolution}")
        references[key] = path

    allowed = {"TCI": (10,)} if product.level == "L1C" else ASSET_RESOLUTIONS
    for element in product_document.findall(".//IMAGE_FILE"):
        path = pathlib.PurePosixPath(element.text)
        if product.level == "L1C":
            if path.name.endswith("_TCI"):
                add_reference("TCI", 10, path.with_suffix(".jp2").as_posix())
        else:
            _, _, tail = path.name.rpartition("_")
            prefix = path.name.removesuffix("_" + tail)
            kind = prefix.rsplit("_", 1)[-1]
            if kind in allowed and tail.removesuffix("m").isdigit():
                resolution = int(tail.removesuffix("m"))
                if resolution in allowed[kind]:
                    add_reference(kind, resolution, path.with_suffix(".jp2").as_posix())
    quality_kinds = {"MSK_CLDPRB": "CLD", "MSK_SNWPRB": "SNW"}
    if product.level == "L2A":
        for element in tile_document.findall(".//MASK_FILENAME"):
            kind = quality_kinds.get(element.get("type"))
            if kind is not None:
                path = pathlib.PurePosixPath(element.text)
                resolution = int(path.stem.rsplit("_", 1)[-1].removesuffix("m"))
                if resolution in allowed[kind]:
                    add_reference(kind, resolution, path.as_posix())
    require(set(references) == {(kind, value) for kind, values in allowed.items() for value in values},
            "original SAFE XML has an incomplete auxiliary inventory")
    inventory = {pathlib.Path(member["path"]).relative_to(root).as_posix()
                 for member in authentication["materialized_product"]["required_members"]}
    require(set(references.values()) <= inventory, "auxiliary input is outside the authenticated inventory")
    native_assets = [((item.kind.value, item.resolution_metres), item.path) for item in product.assets if item.present]
    require(len(native_assets) == len(references) and dict(native_assets) == references,
            "native auxiliary inventory differs from original SAFE XML")
    grid_records = tile_document.findall(".//Tile_Geocoding/Geoposition")
    grids = {int(record.get("resolution")): (
        float(record.findtext("ULX")), float(record.findtext("XDIM")), 0.0,
        float(record.findtext("ULY")), 0.0, float(record.findtext("YDIM")),
    ) for record in grid_records}
    epsg = int(tile_document.findtext(".//Tile_Geocoding/HORIZONTAL_CS_CODE").removeprefix("EPSG:"))
    classes = {int(record.findtext("SCENE_CLASSIFICATION_INDEX")):
               record.findtext("SCENE_CLASSIFICATION_TEXT")
               for record in product_document.findall(".//Scene_Classification_ID")}
    quantities = {}
    for kind in ("AOT", "WVP"):
        if kind not in allowed:
            continue
        record = product_document.find(f".//{kind}_QUANTIFICATION_VALUE")
        require(record is not None and record.text is not None,
                f"original SAFE XML lacks {kind} quantification")
        value = float(record.text)
        unit = record.get("unit")
        require(math.isfinite(value) and value > 0 and bool(unit),
                f"original SAFE XML has invalid {kind} quantification or units")
        quantities[kind] = (value, unit)
    return references, grids, epsg, classes, quantities


def verify_asset_metadata(reader, reference, kind, resolution, grid, epsg, classes, quantities):
    asset = reader.sentinel2_asset
    label = f"{kind}:{resolution}m"
    require((asset.kind.value, asset.resolution_metres) == (kind, resolution), f"{label}: incorrect identity")
    require(asset.transform.to_gdal() == grid and asset.crs.to_epsg() == epsg, f"{label}: incorrect native grid")
    require(reader.shape == reference.shape and reader.dtypes == reference.dtypes, f"{label}: incorrect native type or shape")
    require(reference.count == (3 if kind == "TCI" else 1), f"{label}: incorrect reference component count")
    require(asset.classes == (classes if kind == "SCL" else {}), f"{label}: incorrect scene classes")
    nodata = next((code for code, text in classes.items() if text == "SC_NODATA"), None) if kind == "SCL" else None
    require(asset.nodata == nodata and (kind != "SCL" or nodata is not None), f"{label}: incorrect nodata")
    expected = quantities.get(kind, (None, "%" if kind in ("CLD", "SNW") else None))
    require((asset.quantification, asset.units) == expected, f"{label}: incorrect source quantification or units")


def qualify_asset(reader, reference, stream, pool):
    import cupy as cp
    from cugeo.raster._ffi.errors import ErrorCode
    from cugeo.raster.errors import UnsupportedError

    asset = reader.sentinel2_asset
    kind, resolution = asset.kind.value, asset.resolution_metres
    label = f"{kind}:{resolution}m"
    x, y, w, h = reference.width // 3 + 3, reference.height // 4 + 1, 79, 61
    from rasterio.windows import Window as ReferenceWindow
    window = cugeo.raster.windows.Window(x, y, w, h)
    indexes = (3, 1, 3) if kind == "TCI" else 1
    expected = reference.read(list(indexes) if kind == "TCI" else indexes,
                              window=ReferenceWindow(x, y, w, h))
    with stream:
        full = reader.read(indexes=None, stream=stream, jpeg2000_pool=pool)
        destination = cp.full((*expected.shape[:-1], w + 16), 191, dtype=expected.dtype)
        view = destination[..., :w]
        result = reader.read(indexes, window=window, out=view, stream=stream, jpeg2000_pool=pool)
        require(result is view, f"{label}: padded window output identity changed")
        require(bool((destination[..., w:].get() == 191).all()), f"{label}: row padding changed")
        comparisons = [compare_pixels(full[i-1].get(), reference.read(i), f"{label}: component {i}")
                       for i in reference.indexes]
        pixels = compare_pixels(view.get(), expected, f"{label}: selected window")
        invalid = cugeo.raster.windows.Window(x + 0.5, y, w, h)
        try:
            reader.read(indexes, window=invalid, out=view, stream=stream, jpeg2000_pool=pool)
        except UnsupportedError as error:
            require(error.code == ErrorCode.UNSUPPORTED,
                    f"{label}: incorrect refusal class for fractional window")
        else:
            raise QualificationError(f"{label}: fractional native window was accepted")
        compare_pixels(view.get(), expected, f"{label}: rejected operation output")
    return {
        "kind": kind, "resolution_metres": resolution, "shape": reader.shape,
        "dtypes": reader.dtypes, "transform": asset.transform.to_gdal(), "epsg": asset.crs.to_epsg(),
        "quantification": asset.quantification, "units": asset.units,
        "classes": dict(asset.classes), "nodata": asset.nodata,
        "full": comparisons, "window": pixels,
        "fractional_window": {"code": ErrorCode.UNSUPPORTED, "output_unchanged": True},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", type=pathlib.Path)
    parser.add_argument(
        "--band",
        action="append",
        dest="bands",
        type=parse_band,
        metavar="BAND[:METRES]",
        help="repeatable spectral selection; stored resolution is required for ambiguous bands",
    )
    parser.add_argument("--output", type=pathlib.Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--subdatasets", action="store_true", help="qualify the four complete compact groups")
    mode.add_argument("--assets", action="store_true", help="qualify all standalone auxiliary resolutions")
    parser.add_argument(
        "--corpus-manifest",
        type=pathlib.Path,
        help="pinned corpus inventory; use the original manifest.safe for T18TWL L1C",
    )
    parser.add_argument(
        "--conversion-memory-budget-bytes",
        type=int,
        help="CUDA read budget in bytes for the Float32 comparison (default: 1 GiB)",
    )
    args = parser.parse_args(argv)
    budget = args.conversion_memory_budget_bytes
    if budget is not None and not 1 <= budget < 1 << 64:
        parser.error("--conversion-memory-budget-bytes must be a positive uint64")
    auxiliary_mode = args.subdatasets or args.assets
    if auxiliary_mode and (args.bands or budget is not None):
        parser.error("group and asset modes cannot be combined with band selection or the Float32 read budget")
    conversion_memory_budget_bytes = None if auxiliary_mode else budget or (1 << 30)
    product = None
    result = {"status": "failed", "bands": []}
    status = 1
    try:
        if not os.path.lexists(args.product):
            raise OptionalResourceUnavailable(
                f"missing optional product: {args.product}"
            )
        input_state = None
        if args.corpus_manifest is not None:
            if not os.path.lexists(args.corpus_manifest):
                raise OptionalResourceUnavailable(f"missing optional corpus manifest: {args.corpus_manifest}")
            input_state = qualification_input_state(args.product, args.corpus_manifest)
        gdal.UseExceptions()
        require(gdal.VersionInfo("RELEASE_NAME") == "3.8.4", "GDAL 3.8.4 is required")
        product = cugeo.raster.open(args.product)
        require(
            isinstance(product, Sentinel2Product),
            "path is not a SAFE product",
        )
        authentication = None
        if auxiliary_mode:
            require(product.level in ("L1C", "L2A"), "auxiliary qualification requires compact L1C or L2A")
            reference = group_reference()
            authentication = result["authentication"] = authenticate_product(product, args.corpus_manifest)
            if args.subdatasets:
                names = group_names(product, reference)
                typed_ids = native_group_ids(product, names)
            bands = product.bands
        else:
            bands = select_bands(product, args.bands)
            if product.level == "L1B" or args.corpus_manifest is not None:
                authentication = result["authentication"] = authenticate_product(product, args.corpus_manifest)
                for band in bands:
                    component_path(product, band, authentication)
        try:
            import cupy as cp
        except ImportError as error:
            raise OptionalResourceUnavailable(
                f"CuPy is unavailable: {error}"
            ) from error
        try:
            if cp.cuda.runtime.getDeviceCount() == 0:
                raise OptionalResourceUnavailable("CUDA device is unavailable")
        except cp.cuda.runtime.CUDARuntimeError as error:
            if error.status in (35, 100):
                raise OptionalResourceUnavailable(
                    f"CUDA device is unavailable: {error}"
                ) from error
            raise
        stream = cp.cuda.Stream(non_blocking=True)
        require(stream.ptr != 0, "qualification requires a non-default stream")
        root = pathlib.Path(product.path)
        level = product.level
        native = cugeo.raster._core._library_path().resolve()
        try:
            codec_version = importlib.metadata.version("nvidia-nvjpeg2k-cu13")
        except importlib.metadata.PackageNotFoundError:
            codec_version = None
        result["identity"] = {
            "product": root.name,
            "level": level,
            "processing_baseline": product.processing_baseline,
            "product_xml_sha256": sha256(product_xml(product)),
            "source_metadata": dict(product.source_metadata),
            "native_library": {"path": str(native), "sha256": sha256(native)},
            "cugeo_raster_module": cugeo.raster.__file__,
            "cugeo_raster_capabilities": cugeo.raster.diagnostics.capabilities(),
            "gdal": gdal.VersionInfo("RELEASE_NAME"),
            "cupy": cp.__version__,
            "nvjpeg2k_package": codec_version,
            "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
            "cuda_driver_api": cp.cuda.runtime.driverGetVersion(),
            "stream": stream.ptr,
            "gpu": cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())[
                "name"
            ].decode(),
            "python": sys.version,
            "conversion_memory_budget_bytes": conversion_memory_budget_bytes,
            "host": platform.node(),
        }
        if level != "L1B":
            tile = pathlib.PurePosixPath(bands[0].path).parts[1]
            tile_xml = root / "GRANULE" / tile / "MTD_TL.xml"
            result["identity"]["tile_xml_sha256"] = sha256(tile_xml)
        if args.assets:
            result["identity"]["rasterio"] = reference.__version__
            result["identity"]["rasterio_gdal"] = reference.__gdal_version__
            items, grids, epsg, classes, quantities = asset_reference_inventory(product, tile_xml, authentication)
            result["assets"] = []
            with ExitStack() as owners:
                pool = owners.enter_context(group_decoder_pool(cp))
                facts = pool.info()
                result["identity"]["asset_decoder_capacity_bytes"] = facts.device_resource.hard_capacity_bytes
                result["identity"]["asset_pinned_capacity_bytes"] = facts.pinned_resource.hard_capacity_bytes
                readers = {
                    key: owners.enter_context(product.open_asset(key[0], resolution_metres=key[1]))
                    for key in items
                }
                product.close()
                for (kind, resolution), path in items.items():
                    with reference.open(root / path, driver="JP2OpenJPEG") as raw:
                        reader = readers[(kind, resolution)]
                        verify_asset_metadata(reader, raw, kind, resolution, grids[resolution],
                                              epsg, classes, quantities)
                        result["assets"].append(qualify_asset(reader, raw, stream, pool))
        elif args.subdatasets:
            result["identity"]["rasterio"] = reference.__version__
            result["identity"]["rasterio_gdal"] = reference.__gdal_version__
            result["groups"] = []
            counts = (4, 6, 3, 3) if level == "L1C" else (4, 11, 7, 3)
            product.close()
            prior_directory = pathlib.Path.cwd()
            with TemporaryDirectory() as scratch, group_decoder_pool(cp) as pool:
                facts = pool.info()
                result["identity"]["group_decoder_capacity_bytes"] = facts.device_resource.hard_capacity_bytes
                result["identity"]["group_pinned_capacity_bytes"] = facts.pinned_resource.hard_capacity_bytes
                os.chdir(scratch)
                try:
                    for name, native_id, count in zip(names, typed_ids, counts, strict=True):
                        result["groups"].append(qualify_group(name, native_id, count, stream, reference, pool))
                finally:
                    os.chdir(prior_directory)
        else:
            for band in bands:
                result["bands"].append(qualify_band(
                    product, band, stream, authentication,
                    conversion_memory_budget_bytes=conversion_memory_budget_bytes,
                ))
                print(
                    f"{band.name}:{band.resolution_metres}: metadata, full, window, and reduced reads match GDAL",
                    file=sys.stderr,
                )
            require_complete_comparisons(result["bands"], bands)

            result["catalog_closed_before_read"] = []
            with retain_bands_and_close_catalog(product, bands, authentication) as retained:
                for band, (late, path) in zip(bands, retained, strict=True):
                    window = cugeo.raster.windows.Window(0, 0, min(64, late.width), min(64, late.height))
                    tile_pixels, receipt = device_read(
                        late, stream, (window.height, window.width), window=window, pad=24
                    )
                    jp2 = component_reference(path)
                    comparison = compare_pixels(
                        tile_pixels,
                        jp2.GetRasterBand(1).ReadAsArray(*window.flatten()),
                        "read after catalog close",
                    )
                    jp2 = None
                    result["catalog_closed_before_read"].append(
                        source_record(product, band, authentication) | receipt_facts(receipt) | comparison
                    )
        if authentication is not None:
            require(
                input_state is not None
                and input_state == qualification_input_state(args.product, args.corpus_manifest),
                "authenticated SAFE input changed during qualification",
            )
        result["status"] = "checked"
        status = 0
    except (
        QualificationError,
        acquisition.ContractError,
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        ImportError,
    ) as error:
        optional = isinstance(error, OptionalResourceUnavailable)
        status = 77 if optional else 1
        result["status"] = (
            "skipped"
            if optional
            else "unavailable"
            if isinstance(error, UnavailableReference)
            else "failed"
        )
        result["error"] = str(error)
        if isinstance(error, QualificationError) and error.report is not None:
            result["failed_metadata"] = error.report
        print(f"{'SKIP' if optional else 'FAIL'} {error}", file=sys.stderr)
    finally:
        if product is not None:
            product.close()

    text = json.dumps(result, indent=2, default=list)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return status


if __name__ == "__main__":
    sys.exit(main())
