# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import struct

def wkb_point(x, y):
    return struct.pack('<BIdd', 1, 1, x, y).hex()

def wkb_empty_point():
    return struct.pack('<BIdd', 1, 1, math.nan, math.nan).hex()

def wkb_polygon(rings):
    out = struct.pack('<BII', 1, 3, len(rings))
    for ring in rings:
        out += struct.pack('<I', len(ring))
        for x, y in ring:
            out += struct.pack('<dd', x, y)
    return out.hex()

def wkb_multipolygon(polygons):
    out = struct.pack('<BII', 1, 6, len(polygons))
    for rings in polygons:
        out += bytes.fromhex(wkb_polygon(rings))
    return out.hex()

def square(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]

TRIP_ROWS = 48
BASE_US = 1_705_276_800_000_000  # 2024-01-15 00:00:00 UTC
DAY_US = 86_400_000_000

RIDE_MS = {
    36: -1,
    39: -4_700_000_000_000_000,
    42: -4_523_372_036_854_775,
    44: 4_700_000_000_000_000,
    45: 4_700_000_000_000_000,
    46: 4_523_372_036_854_775,
    47: 1,
}
FAR_US = 9_215_576_668_800_000_000        # 294000-01-01 00:00:00
BIG = 10**18

def big_value(i):
    """numeric_div rounds near-1e18 quotients to scale 0: vendors 'a' (BIG + 1/8)
    and 'c' (BIG) therefore tie. Exact-rational ordering would put 'c' first.
    The NULL vendor's scale-20 average exceeds a 38-digit common-scale coefficient."""
    vendor = i % 6
    if vendor == 0:
        return 1 if i == 0 else 0
    if vendor == 1:
        return BIG + 1 if i == 1 else BIG
    if vendor in (2, 5):
        return None
    if vendor == 3:
        return BIG
    return i
EARLIEST_US = -210_835_180_800_000_000    # 4713-11-24 00:00:00 BC (PostgreSQL's minimum)

RKEY = {2: 1, 15: 1, 41: 1, 45: 1, 9: 2, 40: 2, 6: None, 27: None}

def trip_rows():
    rows = []
    for i in range(TRIP_ROWS):
        # Pickup: points on a half-unit lattice around (5, 5) so that several
        # distances tie (exercising the row-id tie break); NULL and EMPTY rows.
        if i in (40, 41):
            pickup = wkb_point(50.0, 50.0)  # the float-overflow rows stay out of the spatial cases
        elif i % 11 == 3:
            pickup = None
        elif i % 13 == 5:
            pickup = wkb_empty_point()
        else:
            pickup = wkb_point(((i * 7) % 21) * 0.5, ((i * 5) % 19) * 0.5)
        dropoff = None if i % 9 == 2 else wkb_point(((i * 3) % 17) * 0.5 + 0.25,
                                                    ((i * 11) % 23) * 0.5)
        fare = None if i % 9 == 4 else ((i * 37) % 5000) - 700  # cents, some negative
        tips = {7: math.nan, 30: math.nan, 12: -0.0, 20: 0.0, 25: math.inf,
                26: -math.inf, 40: 1e308, 41: 1.5e308}
        if i in tips:
            tip = tips[i]
        elif i % 10 == 9:
            tip = None
        else:
            tip = ((i * 13) % 17) * 0.25 - 1.0
        pickup_us = None if i % 8 == 6 else BASE_US + (i // 4) * 17 * DAY_US + i * 1_234_567
        dropoff_us = (None if pickup_us is None or i % 7 == 1
                      else pickup_us + 60_000_000 + i * 98_765_432)
        # Millisecond event close to the pickup: equal at whole milliseconds,
        # otherwise just below/above it by less than one millisecond's worth.
        if pickup_us is None:
            event_ms = None
        else:
            event_ms = pickup_us // 1000 + (0 if i % 3 == 0 else (1 if i % 3 == 1 else -1))
        vendor = [None, 'a', 'b', 'c', 'ä', 'b'][i % 6]
        passengers = None if i % 7 == 5 else (i % 6) + 1
        # A millisecond Duration (PostgreSQL interval); rows 44 and 45 are
        # huge, so a sum over both leaves the microsecond interval range.
        # The interval range in milliseconds is +-9223372036854775 (exactly
        # 9223372036854775000 us): {44, 46} sums to its maximum and {39, 42}
        # to its minimum; adding row 47 (+1) or row 36 (-1) leaves it.
        if i % 5 == 3:
            ride_ms = None
        elif i in RIDE_MS:
            ride_ms = RIDE_MS[i]
        else:
            ride_ms = ((i * 7919) % 4_000_000) - 500_000
        # A far-future timestamp on row 22 only (inside the POINT (5 5)
        # radius 3 but never among its 5 nearest rows): subtracting the
        # earliest PostgreSQL timestamp from it leaves the interval range.
        far_us = FAR_US if i == 22 else None
        rows.append(dict(id=1000 + i, pickup=pickup, dropoff=dropoff, fare=fare, tip=tip,
                         pickup_us=pickup_us, dropoff_us=dropoff_us, event_ms=event_ms,
                         vendor=vendor, passengers=passengers, ride_ms=ride_ms,
                         far_us=far_us, big=big_value(i), rkey=RKEY.get(i, 1000 + i)))
    return rows

ZONES = [
    dict(zone_id=1, name='Z1', boundary=wkb_polygon([square(2, 2, 8, 8)])),
    dict(zone_id=2, name='Z2', boundary=wkb_multipolygon([[square(0, 0, 1.5, 1.5)],
                                                          [square(9, 9, 10, 10)]])),
    dict(zone_id=3, name='dup', boundary=wkb_polygon([square(0, 0, 3, 3)])),
    dict(zone_id=4, name='dup', boundary=wkb_polygon([square(6, 6, 9, 9)])),
    dict(zone_id=5, name='hole', boundary=wkb_polygon([square(1, 1, 9, 9), square(4, 4, 6, 6)])),
]

ZONES_NULL = ZONES + [dict(zone_id=6, name='null', boundary=None)]

# `zone_m`: one geometry column of Points beside Polygons and a MultiPolygon,
# with a NULL and an EMPTY Point row. Decoded family by family, a part of it
# holding only Point, EMPTY Point or NULL rows has the Point layout and any
# other part the region layout; a breaker over its chunks merges both.
ZONES_MIXED = [
    dict(zone_id=1, name='p1', boundary=wkb_point(2.5, 3.5)),
    dict(zone_id=2, name='Z1', boundary=wkb_polygon([square(2, 2, 8, 8)])),
    dict(zone_id=3, name='null', boundary=None),
    dict(zone_id=4, name='e', boundary=wkb_empty_point()),
    dict(zone_id=5, name='Z2', boundary=wkb_multipolygon([[square(0, 0, 1.5, 1.5)],
                                                          [square(9, 9, 10, 10)]])),
    dict(zone_id=6, name='p2', boundary=wkb_point(-1.25, 7.0)),
    dict(zone_id=7, name='hole', boundary=wkb_polygon([square(1, 1, 9, 9), square(4, 4, 6, 6)])),
]

# `zone_k`: region rows whose SQL keys repeat (two rows share zone_id 3 and
# name 'dup') or are NULL (a NULL zone_id, NULL names), and a zone no Point
# reaches: the SPATIAL_JOIN region reduction merges per-region-row partials
# by the SQL keys, never by region row.
ZONES_KEYED = [
    dict(zone_id=1, name='Z1', boundary=wkb_polygon([square(2, 2, 8, 8)])),
    dict(zone_id=2, name=None, boundary=wkb_multipolygon([[square(0, 0, 1.5, 1.5)],
                                                          [square(9, 9, 10, 10)]])),
    dict(zone_id=3, name='dup', boundary=wkb_polygon([square(0, 0, 3, 3)])),
    dict(zone_id=3, name='dup', boundary=wkb_polygon([square(6, 6, 9, 9)])),
    dict(zone_id=None, name=None, boundary=wkb_polygon([square(1, 1, 9, 9),
                                                        square(4, 4, 6, 6)])),
    dict(zone_id=None, name='far', boundary=wkb_polygon([square(20, 20, 21, 21)])),
]

# `zone_d`: KNN targets built to tie. Row 2 duplicates row 1, row 3 mirrors
# row 1 across x = 5 (the lattice pickups on x = 5 are equidistant), a
# MultiPolygon, an EMPTY and a NULL boundary (never eligible), and a far zone.
# Only tie-safe outputs (distances, per-query counts, or every eligible
# target) are compared over it. `w` differs between tied rows and its sums
# depend on the order (0.1 + 0.2 + 0.3 != 0.3 + 0.2 + 0.1), so an average of
# it over every eligible target checks the tie order itself.
ZONES_KNN_TIES = [
    dict(zone_id=1, name='a', w=0.1, boundary=wkb_polygon([square(2, 2, 4, 4)])),
    dict(zone_id=2, name='a2', w=0.2, boundary=wkb_polygon([square(2, 2, 4, 4)])),
    dict(zone_id=3, name='b', w=0.3, boundary=wkb_polygon([square(6, 2, 8, 4)])),
    dict(zone_id=4, name='m', w=0.7, boundary=wkb_multipolygon([[square(0, 8, 1, 9)],
                                                                [square(9, 0, 10, 1)]])),
    dict(zone_id=5, name='e', w=1.1, boundary=struct.pack('<BII', 1, 3, 0).hex()),
    dict(zone_id=6, name='n', w=None, boundary=None),
    dict(zone_id=7, name='far', w=1e-3, boundary=wkb_polygon([square(20, 20, 21, 21)])),
]

# Targets beyond binary32 maximum distance have captured NULL ST_Distance
# despite non-NULL, non-EMPTY operands; ranking fills them after NULL/EMPTY targets.
ZONES_KNN_RANKED = ZONES_KNN_TIES + [
    dict(zone_id=8, name='beyond', w=0.5, boundary=wkb_polygon([square(1e39, 0, 2e39, 1e39)])),
    dict(zone_id=9, name='edge', w=0.9, boundary=wkb_polygon([square(3.5e38, 0, 4e38, 1)])),
]

# `zone_g`: KNN targets no pickup or dropoff Point is equidistant from (the
# generator verifies it), so the k nearest targets are unique for any k and
# any subset: target keys may be compared.
ZONES_KNN_GENERAL = [
    dict(zone_id=1, name='g1', w=0.1, boundary=wkb_polygon([square(2.1, 2.3, 3.7, 3.9)])),
    dict(zone_id=2, name='g2', w=0.2, boundary=wkb_polygon([square(6.2, 1.9, 7.9, 3.3)])),
    dict(zone_id=3, name='g3', w=0.3,
         boundary=wkb_multipolygon([[square(0.3, 7.7, 1.1, 8.6)],
                                    [square(8.8, 6.1, 9.6, 6.9)]])),
    dict(zone_id=4, name='g4', w=0.7, boundary=wkb_polygon([square(4.6, 5.4, 5.3, 6.2)])),
    dict(zone_id=5, name='g5', w=1.3, boundary=wkb_polygon([square(3.3, 8.9, 4.1, 9.7)])),
]

POINT_P = (5.0, 5.0)
Q3_POLYGON_WKT = 'POLYGON ((3 3, 7 3, 7 7, 3 7, 3 3))'
LINESTRING_WKT = 'LINESTRING (0 0, 10 10)'
