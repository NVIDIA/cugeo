# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Path configuration and native-owned L1B product descriptor bindings."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Datastrip:
    metadata_path: Path

    @property
    def path(self):
        return self.metadata_path.parent


@dataclass(frozen=True, slots=True)
class Granule:
    metadata_path: Path
    path: Path
    name: str
    detector: str
    position: int
    pixel_origin: int
    sizes: dict
    images: dict

    def size(self, resolution):
        return tuple(self.sizes[str(resolution)])


@dataclass(frozen=True, slots=True)
class L1BProduct:
    root: Path
    datastrip: Datastrip | None = None
    granules: tuple = ()

    @classmethod
    def from_native(cls, fields):
        granules = tuple(Granule(**{**g, 'path': Path(g['path']), 'metadata_path':Path(g['metadata_path']),
            'detector': 'D' + g['detector'],
            'images': {k: Path(v) for k, v in g['images'].items()}}) for g in fields['granules'])
        return cls(Path(fields['root']), Datastrip(Path(fields['datastrip'])), granules)


def product_from_paths(granule: Path, datastrip_metadata: Path) -> L1BProduct:
    """Configure explicit paths; native model open reads and validates resources."""
    return L1BProduct(Path(granule), Datastrip(Path(datastrip_metadata)))


def open_product(root: Path) -> L1BProduct:
    """Configure a SAFE root; native model open inventories the product."""
    return L1BProduct(Path(root))
