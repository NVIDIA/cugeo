# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-only temporal sampling for one planned detector granule."""

import numpy as np
from physical.bands import band as band_info


class _SolarSampling:
    """Borrow a live, serial PhysicalModel; return caller-owned host vectors.

    Row is the default. Approximate policies evaluate one shared anchor state
    per granule, at the finest band's midpoint (band name breaks ties).
    Midpoint arrays are immutable broadcasts; linear arrays own their storage.
    The caller owns model lifetime and any context/thread admission.
    """

    def __init__(self, model, bands, detector, policy="row", *, receipt):
        self.model, self.bands, self.detector = model, bands, detector
        self.policy, self.receipt = policy, receipt
        self._solar_vector = None

    def vectors(self, band):
        if self.policy == "row":
            return self.model.sun_vectors(band, self.detector)
        if self._solar_vector is None:
            anchor = min(self.bands, key=lambda b: (int(band_info(b).resolution), b))
            detail = self.model._plan._details[(anchor, self.detector)]
            line = (
                detail["line_offset"]
                + (detail["first_row"] + detail["shape"][0] / 2) * detail["step"]
                + 0.5
            )
            if self.policy == "granule-linear":
                state = self.model.sun_state(anchor, self.detector, line=line)
                self._solar_vector, self._solar_velocity = state[:1], state[1:]
                origin, reference, period = detail["solar_line_timing"]
                self._solar_reference_seconds = origin + (line - reference) * period
            else:
                self._solar_vector = self.model.sun_vectors(anchor, self.detector, lines=[line])
            self._solar_vector.setflags(write=False)
            self.receipt["solar_sampling"] = dict(policy=self.policy, band=anchor, line=line)
        rows = self.model._plan._details[(band, self.detector)]["shape"][0]
        if self.policy == "granule-linear":
            detail = self.model._plan._details[(band, self.detector)]
            origin, reference, period = detail["solar_line_timing"]
            lines = (detail["line_offset"]
                     + (detail["first_row"] + np.arange(rows) + 0.5) * detail["step"] + 0.5)
            delta = (origin - self._solar_reference_seconds) + (lines - reference) * period
            return self._solar_vector + delta[:, None] * self._solar_velocity
        return np.broadcast_to(self._solar_vector, (rows, 3))
