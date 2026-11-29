# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blocking physical/warp ownership for bands of one L1B detector granule."""

import threading
import time
from pathlib import Path

import cupy as cp
import numpy as np
from cugeo.raster import _core
from cugeo.raster._ffi.lifecycle import _close_resources, finalize_or_abort
from physical.config import GridSteps, PhysicalConfiguration, PhysicalParameters
from physical.model import PhysicalModel
from physical.product import product_from_paths
from warp import WarpSession
from _solar import _SolarSampling


class GranuleSession:
    """Open and plan all bands once on one explicit context/stream.

    One native detector atlas serves the plan's union footprint. Each band keeps
    its sensor plan, timing, dimensions and lattice. Call run() serially inside
    this context; returned arrays remain caller-owned after exit. Close physical
    resources after staging; the warp can remain live for source-first work.
    Exit drains the supplied stream before closing any remaining resources.
    """

    _physical_paths = ("granule", "datastrip", "gipp", "dem", "geoid")

    @classmethod
    def _identity(cls, c):
        return tuple(Path(c["paths"][key]).resolve() for key in cls._physical_paths)

    def __init__(
        self,
        configurations,
        *,
        stream,
        session_library,
        inverse_library,
        helper_library,
        grid_step,
        physical_resources=None,
        solar_sampling="row",
    ):
        configs = tuple(configurations)
        bands = tuple(c["calibration"]["band"] for c in configs)
        if not bands or len(set(bands)) != len(bands):
            raise ValueError("A granule requires nonempty distinct bands")
        self.identity = self._identity(configs[0])
        if any(self._identity(c) != self.identity for c in configs):
            raise ValueError(
                "Physical bands must share granule, datastrip, GIPP, DEM and geoid"
            )
        if not np.isfinite(grid_step) or grid_step <= 0:
            raise ValueError("Positive finite physical grid step required")
        if solar_sampling not in ("row", "granule-midpoint", "granule-linear"):
            raise ValueError("Solar sampling must be row, granule-midpoint or granule-linear")
        self.solar_sampling = solar_sampling
        self.bands, self.stream, self.grid_step = bands, stream, grid_step
        self.libraries = {
            "library": session_library,
            "inverse_library": inverse_library,
            "helper_library": helper_library,
        }
        self._active = False
        self.model = self.warp = None
        self._shared_physical = physical_resources
        self._solar = None

    def __enter__(self):
        if self._active:
            raise RuntimeError("Granule session is already open")
        tick = time.monotonic()
        self.context = cp.cuda.driver.ctxGetCurrent()
        self.thread = threading.get_ident()
        self._active = True
        try:
            with self.stream:
                self._open(tick)
        except BaseException as error:
            if not _close_resources((self,), error):
                error.cleanup_owner = self
            raise
        return self

    def _open(self, tick):
        self._solar = None
        paths = dict(zip(self._physical_paths, self.identity))
        product = product_from_paths(paths["granule"], paths["datastrip"])
        config = PhysicalConfiguration(
            l1b_product=product.root,
            gipp_folder=paths["gipp"],
            dem=paths["dem"],
            geoid=paths["geoid"],
            steps=GridSteps(
                bands_10m=self.grid_step,
                bands_20m=self.grid_step,
                bands_60m=self.grid_step,
            ),
        )
        self.model = PhysicalModel.open(
            config, product=product, resources=self._shared_physical
        )
        if len(self.model.product.granules) != 1:
            raise ValueError("Physical session requires exactly one granule")
        self.granule = self.model.product.granules[0]
        self.detector = self.granule.detector.removeprefix("D")
        self.model.plan(
            PhysicalParameters(detectors=(self.detector,), bands=self.bands)
        )
        self.warp = WarpSession(stream=self.stream, **self.libraries)
        self.receipt = {
            "bands": list(self.bands),
            "detector": self.detector,
            "setup_seconds": time.monotonic() - tick,
            "context": self.context,
            "stream": self.stream.ptr,
        }
        self._solar = _SolarSampling(
            self.model, self.bands, self.detector, self.solar_sampling, receipt=self.receipt
        )

    def validate(self, configuration, *, stream, grid_step):
        if not self._active or self.model is None:
            raise RuntimeError("Granule physical resources are closed")
        if (
            stream is not self.stream
            or grid_step != self.grid_step
            or cp.cuda.driver.ctxGetCurrent() != self.context
            or threading.get_ident() != self.thread
        ):
            raise ValueError("Granule context, stream or grid step differs")
        if (
            configuration["calibration"]["band"] not in self.bands
            or self._identity(configuration) != self.identity
        ):
            raise ValueError("Band is outside the granule physical plan")
        viewing = configuration["geometry"]
        if (
            viewing.get("viewing", "mean") == "nodal"
            and viewing.get("detector") is not None
            and viewing["detector"] != int(self.detector)
        ):
            raise ValueError("Viewing detector differs from the parsed source detector")

    def solar_vectors(self, band):
        """ITRS Sun positions with per-row, constant-midpoint or linear timing.

        Ground positions remain spatially varying in source illumination. The
        temporal approximation is confined to this single detector granule.
        Midpoint vectors broadcast immutable storage; linear vectors own their arrays.
        """
        if not self._active or self.model is None:
            raise RuntimeError("Granule physical resources are closed")
        self._check_binding()
        if band not in self.bands:
            raise ValueError("Band is outside the granule physical plan")
        return self._solar.vectors(band)

    def _check_binding(self):
        if (
            cp.cuda.driver.ctxGetCurrent() != self.context
            or threading.get_ident() != self.thread
        ):
            raise ValueError("Granule context or host thread differs")

    def close_physical(self):
        """Drain and release the model/atlas; caller grids and warp stay live.

        A failure retains the physical owner for retry in its context/thread.
        Further physical run() calls require a new granule session.
        """
        if not self._active or self.model is None:
            return
        self._check_binding()
        self.stream.synchronize()
        self.model.close()
        self.model = None
        self._solar = None

    def close(self):
        """Drain and close; a failure retains owners for retry in their context."""
        if not self._active:
            return
        self._check_binding()
        self.close_physical()
        self.stream.synchronize()
        if self.warp is not None:
            self.warp.close()
        self._active = False
        self.model = self.warp = None

    def __exit__(self, kind, error, traceback):
        if not _close_resources((self,), error) and error is not None:
            error.cleanup_owner = self

    def __del__(self, _abort=_core._abort_process):
        finalize_or_abort(self, "_active", _abort)
