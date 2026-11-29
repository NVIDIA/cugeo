# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference-side file fault at finalized explicit-mask storage, before reopen."""
from pathlib import Path
import sys

from osgeo import gdal

assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
gdal.UseExceptions()
with gdal.Open(sys.argv[1], gdal.GA_Update) as dataset:
    band = dataset.GetRasterBand(1)
    if band.GetMaskFlags() == gdal.GMF_PER_DATASET:
        before = band.ReadRaster()
        mask = band.GetMaskBand()
        value = mask.ReadRaster(0, 0, 1, 1)[0]
        mask.WriteRaster(0, 0, 1, 1, bytes([0 if value else 255]))
        mask.FlushCache()
        assert band.ReadRaster() == before
        Path(sys.argv[2]).write_text('mask-corrupted')
