#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render raster tutorial images, validity and a pixel-georeferencing diagram.

Run through the raster uv project under GPU admission after completing the
write tutorial, passing the original download with --sample. Reprojection
runs on the GPU using the grid from the reprojection tutorial. The read preview uses
every second pixel and the full UInt8 range;
the write preview uses every pixel and the full UInt16 range.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import struct
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SHA256 = 'd7cbe932c7ed74a627706a9e9df99f706df3e5abc7d45a49e9d00677a6b09eb4'
PIXELS_SHA256 = 'fd2c725719f360914363cd074d0ba615db7de59d3ff455bbe0d99ca3084bdd9c'


def read_pixels(path: Path) -> np.ndarray:
    import cugeo.raster as raster

    with raster.open(path) as source:
        out = np.empty((source.count, source.height, source.width), dtype=source.dtypes[0])
        return source.read(out=out)


def chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


def write_png(path: Path, rgb: np.ndarray, description: str) -> None:
    height, width, _ = rgb.shape
    scanlines = b''.join(b'\0' + row.tobytes() for row in rgb)
    path.write_bytes(
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
        + chunk(b'tEXt', b'Description\0' + description.encode('latin-1'))
        + chunk(b'IDAT', zlib.compress(scanlines, 9))
        + chunk(b'IEND', b'')
    )


def write_georeferencing(path: Path, transform) -> None:
    x0, y0 = transform.c, transform.f
    xstep, ystep = transform.a, transform.e
    cx, cy = x0 + xstep / 2, y0 + ystep / 2
    lines = []
    for column in range(5):
        x = 280 + column * 80
        lines.append(f'<line x1="{x}" y1="130" x2="{x}" y2="370"/>')
    for row in range(4):
        y = 130 + row * 80
        lines.append(f'<line x1="280" y1="{y}" x2="600" y2="{y}"/>')
    labels = ''.join(f'<text x="{320 + i * 80}" y="120" text-anchor="middle">{i}</text>' for i in range(4))
    labels += ''.join(f'<text x="264" y="{176 + i * 80}" text-anchor="end">{i}</text>' for i in range(3))
    path.write_text(f'''<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

<svg xmlns="http://www.w3.org/2000/svg" width="900" height="430" viewBox="0 0 900 430" role="img" aria-labelledby="title desc">
<title id="title">Offsets and scales locate the pixel grid</title>
<desc id="desc">The upper-left pixel corner is at easting {x0} and northing {y0}. Each column adds {xstep:.2f} metres to easting; each row changes northing by {ystep:.2f} metres.</desc>
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="rgb(54, 65, 82)"/></marker></defs>
<rect width="900" height="430" rx="8" fill="#fff"/>
<g font-family="system-ui, sans-serif" fill="rgb(23, 33, 43)" font-size="16">
<text x="32" y="36" font-size="21" font-weight="600">Pixel indices → map coordinates</text>
<text x="32" y="63">EPSG:32618 · metres · north-up grid</text>
<rect x="280" y="130" width="320" height="240" fill="rgb(238, 245, 250)"/>
<rect x="280" y="130" width="80" height="80" fill="rgb(255, 240, 212)"/>
<g stroke="rgb(155, 168, 181)" stroke-width="1">{''.join(lines)}</g>
<g fill="rgb(74, 85, 97)">{labels}</g>
<text x="490" y="82" font-size="14">Column</text>
<text x="211" y="339" font-size="14">Row</text>
<path d="M 280 98 H 360" fill="none" stroke="rgb(54, 65, 82)" stroke-width="1.5" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
<text x="382" y="103">X scale: +{xstep:.2f} m per column</text>
<path d="M 633 130 V 210" fill="none" stroke="rgb(54, 65, 82)" stroke-width="1.5" marker-start="url(#arrow)" marker-end="url(#arrow)"/>
<text x="653" y="170">Y scale: {ystep:.2f} m</text>
<text x="653" y="195">per row</text>
<circle cx="280" cy="130" r="6" fill="rgb(84, 133, 0)" stroke="#fff" stroke-width="2"/>
<path d="M 216 130 H 270" fill="none" stroke="rgb(54, 65, 82)" marker-end="url(#arrow)"/>
<text x="32" y="117" font-weight="600">Upper-left corner</text>
<text x="32" y="148">X offset: {x0:,.0f} m</text>
<text x="32" y="174">Y offset: {y0:,.0f} m</text>
<circle cx="320" cy="170" r="5" fill="rgb(180, 91, 0)"/>
<path d="M 210 253 L 252 224 L 313 176" fill="none" stroke="rgb(54, 65, 82)" marker-end="url(#arrow)"/>
<text x="32" y="248" font-weight="600">First pixel centre</text>
<text x="32" y="278">X: {cx:,.2f} m</text>
<text x="32" y="304">Y: {cy:,.2f} m</text>
<text x="280" y="405" font-size="15">Columns increase rightward; rows increase downward.</text>
</g></svg>
''')


def main() -> None:
    import cupy as cp
    import cugeo.raster as raster

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, required=True,
                        help='Path to the original downloaded RGB.byte.tif')
    sample_path = parser.parse_args().sample
    if sha256(sample_path.read_bytes()).hexdigest() != SAMPLE_SHA256:
        raise ValueError('the source does not match the pinned Rasterio file')
    source = read_pixels(sample_path)
    expected = PIXELS_SHA256
    if sha256(np.ascontiguousarray(source.transpose(1, 2, 0)).tobytes()).hexdigest() != expected:
        raise ValueError('the source pixels do not match the GDAL 3.8.4 digest')
    rgb = source[:, ::2, ::2].transpose(1, 2, 0).astype(np.uint8)
    path = ROOT / 'docs/assets/quickstart-source.png'
    write_png(path, rgb, 'Rasterio 1.4.4 RGB.byte.tif, derived from USGS Landsat 7 ETM imagery; CC0 1.0. Every second pixel, UInt8 values displayed directly.')
    print(f'{path.relative_to(ROOT)}: {rgb.shape[1]} x {rgb.shape[0]}')

    with raster.open(sample_path) as dataset:
        masks = np.empty(source.shape, dtype=np.uint8)
        dataset.read_masks(out=masks)
        write_georeferencing(ROOT / 'docs/assets/georeferencing.svg', dataset.transform)
    valid = np.all(masks != 0, axis=0)
    mask_rgb = np.repeat((valid[::2, ::2] * 255).astype(np.uint8)[..., None], 3, axis=2)
    write_png(ROOT / 'docs/assets/valid-footprint.png', mask_rgb,
              'Common valid footprint of Rasterio RGB.byte.tif; white includes every RGB band.')

    with raster.open(sample_path) as dataset:
        pixels = dataset.read()
        destination = cp.empty((dataset.count, 812, 875), dtype=pixels.dtype)
        reprojected, _ = raster.warp.reproject(
            pixels, destination,
            src_transform=dataset.transform, src_crs=dataset.crs,
            src_nodata=dataset.nodata,
            dst_crs=raster.CRS.from_epsg(8857),
            dst_transform=raster.transform.from_origin(-7258000, 3228000, 300, 300),
            resampling=raster.enums.Resampling.nearest,
        )
        reprojected = cp.asnumpy(reprojected)
    reprojected_rgb = np.clip(reprojected[:, ::2, ::2].transpose(1, 2, 0), 0, 255).astype(np.uint8)
    write_png(ROOT / 'docs/assets/reprojected-rgb.png', reprojected_rgb,
              'Rasterio RGB.byte.tif on the tutorial EPSG:8857 Equal Earth grid; every second pixel, nearest-neighbour resampling; CC0 1.0.')

    synthetic = read_pixels(ROOT.parent / 'build/raster-tutorials/synthetic.tif')
    rows, cols = np.indices((256, 256), dtype=np.uint16)
    expected = np.stack((cols, rows, (rows + cols) // 2)) * np.uint16(257)
    np.testing.assert_array_equal(synthetic, expected)
    rgb = (synthetic.transpose(1, 2, 0) // 257).astype(np.uint8)
    path = ROOT / 'docs/assets/synthetic-write.png'
    write_png(path, rgb, 'Synthetic RGB data from the write tutorial; full UInt16 display range.')
    print(f'{path.relative_to(ROOT)}: {rgb.shape[1]} x {rgb.shape[0]}, white point 65535')


if __name__ == '__main__':
    main()
