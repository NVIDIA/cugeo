#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the compact, public-domain Landsat temporal qualification fixture.

GDAL is deliberately an offline fixture generator here.  It is not imported by
cugeo-raster, its Python package, or any runtime path.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.parse
import urllib.request

import numpy as np
from osgeo import gdal, osr


SOURCE_WINDOW = [3300, 3200, 256, 256]
TARGET_BOUNDS = [496785.0, 5429655.0, 502545.0, 5435415.0]
TARGET_SHAPE = [192, 192]
QA_REJECT_MASK = 0x003F
NO_PROVENANCE = 65535

SCENES = [
    {
        "ordinal": 0,
        "item_id": "LC08_L2SP_047026_20190828_20200826_02_T1_SR",
        "pc_item_id": "LC08_L2SP_047026_20190828_02_T1",
        "datetime": "2019-08-28T19:01:37.429983Z",
        "cloud_cover_percent": 4.48,
        "shape": [7961, 7861],
        "stac_proj_transform": [30.0, 0.0, 397785.0, 0.0, -30.0, 5531415.0],
        "product": "LC08_L2SP_047026_20190828_20200826_02_T1",
        "assets": {
            "red": "13407b93a608f8dcdc7e63fc469198bf89d9d838c500f40190a318064f4f965d825a7ca60fc9a5104e1e8e5262685de789713b83bd13da212a00e141e5e869e339e7",
            "nir08": "13400e8d53d2f6868ccd970cea75904192fe141bbf09514ff2823e172ad3680ce1d080c7680e2d43b6a0e18f9092993538516bcb9f85049f4a74fed55515f5883832",
            "qa_pixel": "1340aff9c78309eb13b8488b0f27cb39a875f853c6b4b6f13ba8264934aff318888bbe1035298a19e3eb2875c4d1ccbf98a59737a747b9ce67cd703aadf7124ee47b",
        },
    },
    {
        "ordinal": 1,
        "item_id": "LC08_L2SP_047026_20191015_20200825_02_T1_SR",
        "pc_item_id": "LC08_L2SP_047026_20191015_02_T1",
        "datetime": "2019-10-15T19:01:49.611220Z",
        "cloud_cover_percent": 100.0,
        "shape": [7961, 7861],
        "stac_proj_transform": [30.0, 0.0, 395985.0, 0.0, -30.0, 5531415.0],
        "product": "LC08_L2SP_047026_20191015_20200825_02_T1",
        "assets": {
            "red": "1340794033798af80aec0d992f95554ba7ae17568db47194391682593d9fd18f2b5640368762229b676f32d97e8e4081fc9643df95682b0ecbaac83aebc8d88c1f6b",
            "nir08": "1340bbb7c33538a2cca2f8ce2bfae2b7abc488223c0cb808404cd2db4c7768e47d03bf9e8539f57c4e1622b33bbc0587ba8321b19f036885154001e6e0ad3a2e4bb3",
            "qa_pixel": "1340f00c7821f7c86731f559e03325126b9ac76018ccf030d72744136615958832bb95f761eeef913e48060cf147fa03ca129c958877247f114d204a7ce0a9c345b4",
        },
    },
    {
        "ordinal": 2,
        "item_id": "LC08_L2SP_047026_20191031_20200825_02_T1_SR",
        "pc_item_id": "LC08_L2SP_047026_20191031_02_T1",
        "datetime": "2019-10-31T19:01:49.552489Z",
        "cloud_cover_percent": 17.39,
        "shape": [7961, 7861],
        "stac_proj_transform": [30.0, 0.0, 395985.0, 0.0, -30.0, 5531415.0],
        "product": "LC08_L2SP_047026_20191031_20200825_02_T1",
        "assets": {
            "red": "13406303cccc8083457cfe968fe84390cded3e5df1b96ac7ef86c3124c710466711fd2b4a13dd2022f60cf0190f16c061a4fa8c295b0a3f60d069c7cc7a38bfe69f0",
            "nir08": "13406a6311517b0f331165a8b86781c8e70a7b4ea743ba980365985f5856f131865e0004bdee078511267af4f6159ddc789a0f01f2309a0091a6b4227a63455460a5",
            "qa_pixel": "13407c42e8a2c0d4922704ebc32ea86696d46c9cd5c92629491e8c13372f1cd9a27ae26a05fb386112a20e446cabf473e3f1e8c235adc104e7364bc0999df3101eee",
        },
    },
]

ASSET_SUFFIX = {
    "red": "SR_B4.TIF",
    "nir08": "SR_B5.TIF",
    "qa_pixel": "QA_PIXEL.TIF",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tests/data/temporal_landsat"),
        help="output directory (default: tests/data/temporal_landsat)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace only the known generated files in the output directory",
    )
    parser.add_argument(
        "--reuse-source-crops",
        type=Path,
        help=(
            "offline mode: copy the nine immutable scene crops from this directory "
            "instead of downloading their upstream source products"
        ),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mirror_url(scene: dict[str, object], asset: str) -> str:
    product = str(scene["product"])
    return (
        "https://landsateuwest.blob.core.windows.net/landsat-c2/"
        f"level-2/standard/oli-tirs/2019/047/026/{product}/"
        f"{product}_{ASSET_SUFFIX[asset]}"
    )


def official_item_url(scene: dict[str, object]) -> str:
    return (
        "https://landsatlook.usgs.gov/stac-server/collections/"
        f"landsat-c2l2-sr/items/{scene['item_id']}"
    )


def signed_url(url: str) -> str:
    endpoint = "https://planetarycomputer.microsoft.com/api/sas/v1/sign?"
    request = endpoint + urllib.parse.urlencode({"href": url})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    href = payload.get("href")
    if not isinstance(href, str) or not href.startswith(url + "?"):
        raise RuntimeError("Planetary Computer returned an invalid signed URL")
    return href


def crop_name(scene: dict[str, object], asset: str) -> str:
    date = str(scene["datetime"])[:10].replace("-", "")
    return f"scene_{scene['ordinal']}_{date}_{asset}_u16.tif"


def prepare_destination(path: Path, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {path}; pass --force")


def generate_crop(
    scene: dict[str, object], asset: str, output: Path, force: bool
) -> dict[str, object]:
    prepare_destination(output, force)
    source_url = mirror_url(scene, asset)
    source = gdal.Open("/vsicurl/" + signed_url(source_url), gdal.GA_ReadOnly)
    if source is None:
        raise RuntimeError(f"GDAL could not open {source_url}")
    if [source.RasterYSize, source.RasterXSize] != scene["shape"]:
        raise RuntimeError(f"source shape changed for {scene['item_id']} {asset}")
    stac_transform = scene["stac_proj_transform"]
    expected_geotransform = [
        stac_transform[2],
        stac_transform[0],
        stac_transform[1],
        stac_transform[5],
        stac_transform[3],
        stac_transform[4],
    ]
    if list(source.GetGeoTransform()) != expected_geotransform:
        raise RuntimeError(f"source transform changed for {scene['item_id']} {asset}")
    options = gdal.TranslateOptions(
        format="GTiff",
        srcWin=SOURCE_WINDOW,
        creationOptions=[
            "COMPRESS=NONE",
            "TILED=YES",
            "BLOCKXSIZE=128",
            "BLOCKYSIZE=128",
            "INTERLEAVE=BAND",
        ],
    )
    result = gdal.Translate(str(output), source, options=options)
    if result is None:
        raise RuntimeError(f"GDAL failed to crop {source_url}")
    result.SetMetadataItem("CU_RASTER_FIXTURE", "temporal_landsat_v1")
    result.SetMetadataItem("SOURCE_NOTICE", "USGS/NASA Landsat Program")
    result.SetMetadataItem("SOURCE_STAC_ITEM", official_item_url(scene))
    result.SetMetadataItem("SOURCE_MIRROR_URL", source_url)
    result.SetMetadataItem("SOURCE_FILE_MULTIHASH", scene["assets"][asset])
    result.SetMetadataItem("SOURCE_WINDOW", ",".join(map(str, SOURCE_WINDOW)))
    result.GetRasterBand(1).SetDescription(asset)
    result.FlushCache()
    result = None
    source = None
    return {
        "asset": asset,
        "output": output.name,
        "source_mirror_url": source_url,
        "source_file_multihash": scene["assets"][asset],
        "sha256": sha256(output),
    }


def reuse_crop(
    scene: dict[str, object],
    asset: str,
    source_directory: Path,
    output: Path,
    force: bool,
) -> dict[str, object]:
    prepare_destination(output, force)
    retained = source_directory / crop_name(scene, asset)
    if not retained.is_file():
        raise FileNotFoundError(f"retained source crop is missing: {retained}")
    shutil.copyfile(retained, output)
    if sha256(retained) != sha256(output):
        raise RuntimeError(f"copied source crop changed bytes: {retained}")
    return {
        "asset": asset,
        "output": output.name,
        "source_mirror_url": mirror_url(scene, asset),
        "source_file_multihash": scene["assets"][asset],
        "sha256": sha256(output),
    }


def warp_array(path: Path) -> np.ndarray:
    warped = gdal.Warp(
        "",
        str(path),
        format="MEM",
        outputBounds=TARGET_BOUNDS,
        width=TARGET_SHAPE[1],
        height=TARGET_SHAPE[0],
        resampleAlg="near",
    )
    if warped is None:
        raise RuntimeError(f"GDAL failed to warp {path}")
    array = warped.ReadAsArray()
    warped = None
    return np.asarray(array, dtype=np.uint16)


def write_geotiff(
    path: Path,
    array: np.ndarray,
    data_type: int,
    force: bool,
    nodata: int | None,
    descriptions: list[str],
) -> None:
    prepare_destination(path, force)
    if array.ndim == 2:
        array = array[np.newaxis, :, :]
    bands, height, width = array.shape
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(
        str(path),
        width,
        height,
        bands,
        data_type,
        options=[
            "COMPRESS=NONE",
            "TILED=YES",
            "BLOCKXSIZE=128",
            "BLOCKYSIZE=128",
            "INTERLEAVE=PIXEL",
        ],
    )
    if dataset is None:
        raise RuntimeError(f"GDAL failed to create {path}")
    dataset.SetGeoTransform(
        [TARGET_BOUNDS[0], 30.0, 0.0, TARGET_BOUNDS[3], 0.0, -30.0]
    )
    spatial_reference = osr.SpatialReference()
    spatial_reference.ImportFromEPSG(32610)
    dataset.SetProjection(spatial_reference.ExportToWkt())
    dataset.SetMetadataItem("CU_RASTER_FIXTURE", "temporal_landsat_v1")
    dataset.SetMetadataItem("ORACLE", "offline GDAL nearest warp plus NumPy reducer")
    dataset.SetMetadataItem("QA_REJECT_MASK", f"0x{QA_REJECT_MASK:04x}")
    for band_index in range(bands):
        band = dataset.GetRasterBand(band_index + 1)
        if nodata is not None:
            # Establish the fill value before writing. Otherwise GTiff can
            # elide an all-zero tile as sparse and later reinterpret that
            # unwritten tile as a newly assigned nonzero nodata value.
            band.SetNoDataValue(nodata)
        band.WriteArray(array[band_index])
        band.SetDescription(descriptions[band_index])
    dataset.FlushCache()
    dataset = None


def validate_oracle_invariants(
    any_valid: np.ndarray,
    count: np.ndarray,
    status: np.ndarray,
    first_index: np.ndarray,
    last_index: np.ndarray,
    provenance: dict[str, np.ndarray],
) -> None:
    if not np.array_equal(count > 0, any_valid):
        raise RuntimeError("oracle count and any-valid mask disagree")
    if not np.array_equal(status == 0, any_valid):
        raise RuntimeError("oracle status and any-valid mask disagree")
    if not np.array_equal(status == 1, ~any_valid):
        raise RuntimeError("oracle no-observation status and validity disagree")
    for name, index in (("first", first_index), ("last", last_index)):
        selected = provenance[name]
        if not np.array_equal(selected == NO_PROVENANCE, ~any_valid):
            raise RuntimeError(
                f"{name}-valid provenance sentinel does not match no-observation pixels"
            )
        if not np.array_equal(selected[any_valid], index[any_valid]):
            raise RuntimeError(f"{name}-valid provenance does not match selected scene")
        if np.any(selected[any_valid] >= len(SCENES)):
            raise RuntimeError(f"{name}-valid provenance contains an unknown ordinal")
    if np.any(first_index[any_valid] > last_index[any_valid]):
        raise RuntimeError("first-valid provenance follows last-valid provenance")


def validate_written_oracle(path: Path, expected: np.ndarray) -> None:
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise RuntimeError(f"GDAL could not reopen generated oracle {path}")
    actual = np.asarray(dataset.ReadAsArray())
    dataset = None
    normalized = expected[0] if expected.ndim == 3 and expected.shape[0] == 1 else expected
    if not np.array_equal(actual, normalized):
        raise RuntimeError(f"generated oracle changed during TIFF write/readback: {path}")


def generate_oracles(output: Path, force: bool) -> list[dict[str, object]]:
    values = []
    valid = []
    for scene in SCENES:
        red = warp_array(output / crop_name(scene, "red"))
        nir = warp_array(output / crop_name(scene, "nir08"))
        qa = warp_array(output / crop_name(scene, "qa_pixel"))
        values.append(np.stack([red, nir]))
        valid.append(((qa & QA_REJECT_MASK) == 0) & (red != 0) & (nir != 0))
    value_stack = np.stack(values)
    valid_stack = np.stack(valid)
    any_valid = valid_stack.any(axis=0)
    count = valid_stack.sum(axis=0, dtype=np.uint16)

    first_index = valid_stack.argmax(axis=0)
    last_index = len(SCENES) - 1 - valid_stack[::-1].argmax(axis=0)
    rows, columns = np.indices(any_valid.shape)
    provenance = {
        "first": np.where(any_valid, first_index, NO_PROVENANCE).astype(np.uint16),
        "last": np.where(any_valid, last_index, NO_PROVENANCE).astype(np.uint16),
    }
    status = np.where(any_valid, 0, 1).astype(np.uint8)
    validate_oracle_invariants(
        any_valid,
        count,
        status,
        first_index,
        last_index,
        provenance,
    )

    generated: list[tuple[str, np.ndarray, int, int | None, list[str]]] = []
    for name, index in (("first", first_index), ("last", last_index)):
        selected = np.zeros((2, *any_valid.shape), dtype=np.uint16)
        for band_index in range(2):
            selected[band_index] = np.where(
                any_valid,
                value_stack[index, band_index, rows, columns],
                0,
            )
        generated.extend(
            [
                (
                    f"oracle_{name}_valid_values_u16.tif",
                    selected,
                    gdal.GDT_UInt16,
                    0,
                    ["red", "nir08"],
                ),
                (
                    f"oracle_{name}_valid_provenance_u16.tif",
                    provenance[name],
                    gdal.GDT_UInt16,
                    NO_PROVENANCE,
                    ["scene_ordinal"],
                ),
            ]
        )
    generated.extend(
        [
            (
                "oracle_valid_count_u16.tif",
                count,
                gdal.GDT_UInt16,
                None,
                ["valid_observation_count"],
            ),
            (
                "oracle_status_u8.tif",
                status,
                gdal.GDT_Byte,
                None,
                ["status"],
            ),
        ]
    )

    records = []
    for name, array, data_type, nodata, descriptions in generated:
        path = output / name
        write_geotiff(path, array, data_type, force, nodata, descriptions)
        validate_written_oracle(path, array)
        records.append({"output": name, "sha256": sha256(path)})
    records.append(
        {
            "statistics": {
                "pixels": int(any_valid.size),
                "all_invalid_pixels": int((~any_valid).sum()),
                "valid_count_histogram": {
                    str(value): int((count == value).sum())
                    for value in np.unique(count)
                },
                "last_valid_provenance_histogram": {
                    str(value): int((np.where(any_valid, last_index, NO_PROVENANCE) == value).sum())
                    for value in [0, 1, 2, NO_PROVENANCE]
                },
            }
        }
    )
    return records


def write_manifest(
    output: Path,
    crop_records: list[dict[str, object]],
    oracle_records: list[dict[str, object]],
    force: bool,
) -> Path:
    path = output / "SOURCE_MANIFEST.json"
    prepare_destination(path, force)
    scenes = []
    for scene in SCENES:
        record = {key: value for key, value in scene.items() if key != "assets"}
        record["official_stac_item"] = official_item_url(scene)
        record["source_window"] = SOURCE_WINDOW
        record["assets"] = [
            item for item in crop_records if item["scene_ordinal"] == scene["ordinal"]
        ]
        scenes.append(record)
    manifest = {
        "schema": "curaster-real-temporal-fixture-v1",
        "license": "Public domain; attribution requested",
        "source_notice": "USGS/NASA Landsat Program",
        "source_policy": "https://www.usgs.gov/faqs/are-there-any-restrictions-use-or-redistribution-landsat-data",
        "official_collection": "https://landsatlook.usgs.gov/stac-server/collections/landsat-c2l2-sr",
        "mirror_access": "https://planetarycomputer.microsoft.com/docs/concepts/sas/",
        "generator": "scripts/generate_real_temporal_fixtures.py",
        "qualified_generator_version": gdal.VersionInfo("--version"),
        "scenes": scenes,
        "oracle": {
            "target_crs": "EPSG:32610",
            "target_bounds": TARGET_BOUNDS,
            "target_shape": TARGET_SHAPE,
            "warp": "GDAL nearest-neighbor",
            "candidate_order": "ascending acquisition datetime / scene ordinal",
            "validity": (
                "QA_PIXEL bits 0..5 all zero and both red and NIR samples nonzero"
            ),
            "qa_reject_mask": QA_REJECT_MASK,
            "reducers": ["first_valid", "last_valid", "valid_count"],
            "status": {"0": "valid", "1": "no observations"},
            "no_provenance": NO_PROVENANCE,
            "artifacts": oracle_records,
        },
    }
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path


def write_checksums(output: Path, force: bool) -> None:
    path = output / "SHA256SUMS"
    prepare_destination(path, force)
    files = sorted(
        candidate
        for candidate in output.iterdir()
        if candidate.is_file() and candidate.name not in {path.name, "README.md"}
    )
    path.write_text("".join(f"{sha256(item)}  {item.name}\n" for item in files))


def main() -> int:
    arguments = parse_arguments()
    gdal.UseExceptions()
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    crop_records = []
    reused = arguments.reuse_source_crops
    if reused is not None:
        reused = reused.resolve()
    for scene in SCENES:
        for asset in ("red", "nir08", "qa_pixel"):
            destination = output / crop_name(scene, asset)
            if reused is None:
                record = generate_crop(
                    scene,
                    asset,
                    destination,
                    arguments.force,
                )
            else:
                record = reuse_crop(
                    scene,
                    asset,
                    reused,
                    destination,
                    arguments.force,
                )
            record["scene_ordinal"] = scene["ordinal"]
            crop_records.append(record)
    oracle_records = generate_oracles(output, arguments.force)
    write_manifest(output, crop_records, oracle_records, arguments.force)
    write_checksums(output, arguments.force)
    print(f"generated {len(list(output.iterdir()))} files under {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
