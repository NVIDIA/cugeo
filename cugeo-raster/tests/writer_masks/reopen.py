# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent helper-output reopen oracle; no public writer claim."""

import sys
from pathlib import Path

import numpy as np


def expected(mask_case):
    y, x = np.indices((19, 37))
    pixels = np.stack(
        (
            (x * 3 + y * 7).astype(np.uint8),
            np.array([0, 1, 128, 255], dtype=np.uint8)[(x + y) % 4],
        )
    )
    mask = np.zeros((19, 37), dtype=np.uint8)
    for left, top, width, height in ((3, 2, 31, 13), (8, 7, 15, 12)):
        for row in range(height):
            for col in range(width):
                mask[top + row, left + col] = 255 if (row * width + col) % 4 else 0
    if mask_case >= 2:
        for row in range(19):
            for col in range(37):
                index = row * 37 + col
                mask[row, col] = 255 if (index * 3 + row) % 4 else 0
    return pixels, mask


def main():
    engine, root = sys.argv[1:]
    compared = 0
    for path in sorted(Path(root).glob("*.tif")):
        mask_case = int(path.stem.rsplit("-", 1)[1])
        explicit = mask_case != 0
        pixels, mask = expected(mask_case)
        if engine == "gdal":
            from osgeo import gdal

            assert gdal.VersionInfo("RELEASE_NAME") == "3.8.4"
            gdal.UseExceptions()
            with gdal.Open(str(path)) as dataset:
                np.testing.assert_array_equal(dataset.ReadAsArray(), pixels)
                assert dataset.GetDriver().ShortName == "GTiff"
                assert dataset.RasterCount == 2
                assert dataset.GetGeoTransform() == (100, 2, 0, 200, 0, -2)
                assert dataset.GetSpatialRef().GetAuthorityCode(None) == "4326"
                for index in (1, 2):
                    band = dataset.GetRasterBand(index)
                    assert band.GetNoDataValue() == 0
                    color = gdal.GCI_GrayIndex if index == 1 else gdal.GCI_AlphaBand
                    assert band.GetColorInterpretation() == color
                    flags = gdal.GMF_PER_DATASET if explicit else gdal.GMF_NODATA
                    assert band.GetMaskFlags() == flags
                    if explicit:
                        mask_band = band.GetMaskBand()
                        assert mask_band.GetMetadataItem("NBITS", "IMAGE_STRUCTURE") == "1"
                        block = [16, 16] if path.name.startswith("1-") else [37, 4]
                        assert mask_band.GetBlockSize() == block
                    validity = mask if explicit else np.where(pixels[index - 1] != 0, 255, 0)
                    np.testing.assert_array_equal(band.GetMaskBand().ReadAsArray(), validity)
                assert dataset.GetRasterBand(1).GetScale() == 0.25
                assert dataset.GetRasterBand(1).GetOffset() == -3
        elif engine == "rasterio":
            import rasterio
            from rasterio.enums import ColorInterp, MaskFlags

            assert rasterio.__version__ == "1.4.4"
            assert rasterio.__gdal_version__ == "3.8.4"
            with rasterio.open(path) as dataset:
                np.testing.assert_array_equal(dataset.read(), pixels)
                assert dataset.driver == "GTiff"
                assert dataset.crs.to_epsg() == 4326
                assert dataset.transform.to_gdal() == (100, 2, 0, 200, 0, -2)
                assert dataset.nodatavals == (0, 0)
                assert dataset.colorinterp == (ColorInterp.gray, ColorInterp.alpha)
                assert dataset.scales[0] == 0.25
                assert dataset.offsets[0] == -3
                for index in (1, 2):
                    flags = MaskFlags.per_dataset if explicit else MaskFlags.nodata
                    assert dataset.mask_flag_enums[index - 1] == [flags]
                    validity = mask if explicit else np.where(pixels[index - 1] != 0, 255, 0)
                    np.testing.assert_array_equal(dataset.read_masks(index), validity)
                if explicit:
                    np.testing.assert_array_equal(dataset.dataset_mask(), mask)
        elif engine == "native":
            import cugeo.raster
            from cugeo.raster.windows import Window

            with cugeo.raster.open(path) as dataset:
                pixel_backing = np.full((2, 19, 37 * 2 + 3), 93, dtype=np.uint8)
                output = pixel_backing[:, :, 1:75:2]
                assert dataset.read(out=output) is output
                np.testing.assert_array_equal(output, pixels)
                assert np.all(pixel_backing[:, :, ::2] == 93)
                assert np.all(pixel_backing[:, :, 75:] == 93)
                assert dataset.driver == "GTiff"
                assert dataset.crs.to_epsg() == 4326
                assert dataset.transform.to_gdal() == (100, 2, 0, 200, 0, -2)
                assert dataset.nodatavals == (0, 0)
                assert dataset.scales[0] == 0.25
                assert dataset.offsets[0] == -3
                assert tuple(int(c) for c in dataset.colorinterp) == (1, 6)
                for index in (1, 2):
                    assert [int(f) for f in dataset.mask_flag_enums[index - 1]] == [
                        2 if explicit else 8
                    ]
                for indexes in (None, [2, 1, 2]):
                    selection = [1, 2] if indexes is None else indexes
                    backing = np.full((len(selection), 19, 77), 93, dtype=np.uint8)
                    output = backing[:, :, 1:75:2]
                    assert dataset.read_masks(indexes=indexes, out=output) is output
                    expected_masks = np.stack([
                        mask if explicit else np.where(pixels[i - 1] != 0, 255, 0)
                        for i in selection
                    ])
                    np.testing.assert_array_equal(output, expected_masks)
                    assert np.all(backing[:, :, ::2] == 93)
                    assert np.all(backing[:, :, 75:] == 93)
                backing = np.full((19, 77), 93, dtype=np.uint8)
                output = backing[:, 1:75:2]
                assert dataset.dataset_mask(out=output) is output
                dataset_expected = mask if explicit else np.where(
                    np.any(pixels != 0, axis=0), 255, 0
                )
                np.testing.assert_array_equal(output, dataset_expected)
                assert np.all(backing[:, ::2] == 93)
                assert np.all(backing[:, 75:] == 93)
                crop = np.full((11, 45), 93, dtype=np.uint8)
                output = crop[:, 1:43:2]
                assert dataset.dataset_mask(window=Window(15, 7, 21, 11), out=output) is output
                np.testing.assert_array_equal(output, dataset_expected[7:18, 15:36])
                assert np.all(crop[:, ::2] == 93)
                assert np.all(crop[:, 43:] == 93)
                assert "cupy" not in sys.modules
        else:
            raise ValueError(engine)
        assert not Path(f"{path}.msk").exists()
        assert not Path(f"{path}.MSK").exists()
        compared += 1
    assert compared > 0, "no helper outputs were reopened"
    print(f"{engine}: reopened {compared} helper outputs")


if __name__ == "__main__":
    main()
