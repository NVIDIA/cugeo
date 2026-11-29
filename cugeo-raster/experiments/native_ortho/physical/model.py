# SPDX-FileCopyrightText: Copyright 2024-2025 CS GROUP
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native L1B model configuration, caller-owned arrays and result bindings."""
from __future__ import annotations
import ctypes as C
from dataclasses import dataclass
from pathlib import Path

from physical.config import PhysicalConfiguration, PhysicalParameters
from physical.errors import Sen2VMInputError, UnsupportedSen2VMFeatureError
from physical.native import Native
from physical.product import L1BProduct
from physical.transfer import TransferLedger, recording, to_host


@dataclass(frozen=True, slots=True)
class PhysicalPlan:
    sensors: tuple
    rows: dict
    sen2vm_equivalent_rows: dict
    _details: dict


class PhysicalModel:
    """CPU-only open/plan; compute queues native work on the active CUDA stream.

    Output arrays remain caller-owned and live after close. The model retains
    every submitted output until its native execution completes. Close drains
    model-owned work in its bound current context before releasing scratch.
    Instances are serial and confined to one context and explicit stream.
    """
    @classmethod
    def open(cls, configuration: PhysicalConfiguration, *, max_samples_per_chunk=16_000_000,
             product=None, resources=None):
        if configuration.operation != 'direct' or configuration.iers is not None:
            raise UnsupportedSen2VMFeatureError('native direct location uses the embedded IERS bulletin')
        self = cls.__new__(cls)
        self.configuration = configuration
        self._native = Native() if resources is None else resources._native
        self._owner = C.c_void_p()
        self._leases, self._completed, self._plan = {}, [], None
        self.ledger = TransferLedger()
        explicit = product.datastrip.metadata_path if product is not None and product.datastrip is not None else None
        config = dict(product=str(product.root if product is not None else configuration.l1b_product),
            datastrip=str(explicit) if explicit is not None else None,
            gipp=str(configuration.gipp_folder), dem=str(configuration.dem), geoid=str(configuration.geoid),
            steps=[configuration.steps.bands_10m, configuration.steps.bands_20m, configuration.steps.bands_60m],
            auto_gipp_selection=configuration.auto_gipp_selection,
            use_refining=not configuration.deactivate_available_refining,
            deactivate_ins_raw_shift=configuration.deactivate_ins_raw_shift,
            max_samples_per_chunk=max_samples_per_chunk)
        if resources is None:
            self._native.json_call('open', config, after=(C.byref(self._owner),))
        else:
            with resources._lock:
                resources._guard()
                self._native.json_call('open_shared', config, resources._owner,
                                       after=(C.byref(self._owner),))
        try:
            self.product = L1BProduct.from_native(self._native.describe(self._owner)['product'])
        except BaseException:
            self.close()
            raise
        return self

    def _live(self):
        if not self._owner.value:
            raise Sen2VMInputError('physical model is closed')

    def __enter__(self):
        self._live()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._owner.value:
            try:
                self._native.call('close', C.byref(self._owner))
            finally:
                if not self._owner.value:
                    self._leases.clear()
                    self._completed.clear()

    def __del__(self):
        if getattr(self, '_owner', None) is not None and self._owner.value:
            try:
                self.close()
            except BaseException:
                # CUDA failure can prevent a safe drain; quarantine foreign owners.
                _quarantine.append(self)

    def wait(self):
        self._live()
        self._native.call('wait', self._owner, C.c_size_t(-1).value)
        self._completed.extend(scalar for index, (_, scalar) in self._leases.items() if isinstance(index, int))
        self._leases.clear()

    def plan(self, parameters: PhysicalParameters):
        self._live()
        self.wait()
        self._plan = None
        self._native.json_call('plan', dict(bands=parameters.bands, detectors=parameters.detectors), self._owner)
        descriptors = self._native.describe(self._owner)['plans']
        details = {(d['band'], d['detector']): d for d in descriptors}
        self._plan = PhysicalPlan(tuple(details), {k:(d['first_row'],d['last_row']) for k,d in details.items()},
            {k:d['last_row']+1 for k,d in details.items()}, details)
        return self._plan

    def sun_vectors(self, band_name, detector, *, lines=None):
        """ITRS metre Sun vectors at supplied one-based sensor lines or all lattice rows."""
        import numpy as np
        self._live()
        if self._plan is None:
            raise RuntimeError('call plan() before requesting solar vectors')
        d = self._plan._details[(band_name, detector)]
        if lines is not None:
            lines = np.ascontiguousarray(lines, dtype=np.float64)
            if lines.ndim != 1 or not len(lines) or not np.isfinite(lines).all():
                raise ValueError('solar lines require a nonempty finite one-dimensional array')
        count = d['shape'][0] if lines is None else len(lines)
        output = np.empty((count, 3), dtype=np.float64)
        self._native.call('sun_vectors', self._owner, band_name.encode(), detector.encode(),
                          None if lines is None else lines.ctypes.data_as(C.POINTER(C.c_double)),
                          0 if lines is None else len(lines), output.ctypes.data_as(C.POINTER(C.c_double)), output.size)
        return output

    def sun_state(self, band_name, detector, *, line):
        """ITRS Sun position (m) and first-order velocity (m/s), float64 [2,3]."""
        import numpy as np
        self._live()
        if self._plan is None:
            raise RuntimeError('call plan() before requesting solar state')
        output = np.empty((2, 3), dtype=np.float64)
        self._native.call('sun_state', self._owner, band_name.encode(), detector.encode(), line,
                          output.ctypes.data_as(C.POINTER(C.c_double)), output.size)
        return output

    def preload_terrain(self, *, stream):
        """Prepare planned immutable tiles before independent slot models use them."""
        import cupy as cp
        self._live()
        self._native.call('preload_terrain', self._owner,
                          cp.cuda.driver.ctxGetCurrent(), stream.ptr)

    def compute(self, band_name, detector):
        import cupy as cp
        from physical.grids import DirectLocationGrid, GranuleGridWindow
        self._live()
        if self._plan is None:
            raise RuntimeError('call plan() before computing grids')
        d = self._plan._details[(band_name, detector)]
        stream = cp.cuda.get_current_stream()
        if not stream.ptr:
            raise Sen2VMInputError('native physical compute requires an explicit nondefault CUDA stream')
        values = cp.empty((3, *d['shape']), dtype=cp.float64)
        unresolved = cp.empty((), dtype=cp.uint64)
        index = C.c_size_t()
        # Retain before submission, including a failed partial submission.
        pending = object()
        self._leases[pending] = (values, unresolved)
        self._native.call('compute', self._owner, band_name.encode(), detector.encode(),
            cp.cuda.driver.ctxGetCurrent(), stream.ptr, values.data.ptr, values.nbytes,
            unresolved.data.ptr, C.byref(index))
        self._leases[index.value] = self._leases.pop(pending)
        windows = tuple(GranuleGridWindow(**{**w, 'granule_path':Path(w['granule_path']),
            'image_path':Path(w['image_path']), 'rows':slice(*w['rows'])}) for w in d['granules'])
        return DirectLocationGrid(band=band_name, detector=detector, step=d['step'],
            pixel_offset=d['pixel_offset'], line_offset=d['line_offset'], first_row=d['first_row'],
            values=values, granules=windows, vrt_path=Path(d['vrt_path']),
            uncertified_nodes=unresolved, _ledger=self.ledger)

    def report(self):
        """Completed submitted nodes and unresolved counts; rejected calls add none.

        Native work is drained before the diagnostic u64 scalars are exported.
        The Python transfer ledger covers only these explicit array exports.
        """
        self.wait()
        with recording(self.ledger):
            unresolved = sum(int(to_host(v, label='uncertified-count')) for v in self._completed)
        description = self._native.describe(self._owner)
        return dict(nodes=description['nodes'], uncertified_nodes=unresolved, transfers=self.ledger.summary(),
            transfer_scope='Python array exports only; native uploads are outside this ledger',
            sen2vm_equivalent_rows={f'{b}/D{d}':n for (b,d),n in self._plan.sen2vm_equivalent_rows.items()} if self._plan else {})

    def resource_paths(self):
        self._live()
        return tuple(Path(p) for p in self._native.describe(self._owner)['resources'])


_quarantine = []
