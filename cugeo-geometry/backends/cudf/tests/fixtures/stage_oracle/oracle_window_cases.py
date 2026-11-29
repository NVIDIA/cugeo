# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare output in id order. ROW_NUMBER and NTILE break SQL peer ties with id."""
from __future__ import annotations

from oracle_cases import CASES, EPOCH, SQLSTATE_TO_STATUS

SQLSTATE_TO_STATUS['22014'] = 'CUGEO_GEOMETRY_CUDF_INVALID_NTILE_ARGUMENT'  # argument of ntile must be > 0
SQLSTATE_TO_STATUS['22013'] = 'CUGEO_GEOMETRY_CUDF_INVALID_PRECEDING_OR_FOLLOWING_SIZE'  # invalid preceding or following size

# The rows without the two huge tips (1e308, 1.5e308), whose sum overflows.
FINITE = 'WHERE id < 1040 '

CASES += [
    # Ranking over ORDER BY peers (passengers DESC NULLS FIRST), then
    # ROW_NUMBER / NTILE with id as a last key (a second WINDOW).
    ('win_rank', True, 'iiiffii', """
        SELECT id, rank() OVER p, dense_rank() OVER p, percent_rank() OVER p,
               cume_dist() OVER p, row_number() OVER q, ntile(3) OVER q
        FROM trip
        WINDOW p AS (PARTITION BY vendor ORDER BY passengers DESC),
               q AS (PARTITION BY vendor ORDER BY passengers DESC, id)
        ORDER BY id"""),
    # The default frame (RANGE UNBOUNDED PRECEDING .. CURRENT ROW): each
    # row's frame ends with its last ORDER BY peer.
    ('win_running', True, 'iiiinnnnffffttii', f"""
        SELECT id, count(*) OVER w, count(tip) OVER w, sum(passengers) OVER w,
               sum(big) OVER w, sum(fare) OVER w, avg(passengers) OVER w, avg(fare) OVER w,
               sum(tip) OVER w, avg(tip) OVER w, min(tip) OVER w, max(tip) OVER w,
               {EPOCH.format('min(pickup_ts) OVER w')}, {EPOCH.format('max(pickup_ts) OVER w')},
               first_value(passengers) OVER w, last_value(passengers) OVER w
        FROM trip {FINITE}
        WINDOW w AS (PARTITION BY vendor ORDER BY passengers)
        ORDER BY id"""),
    # Without ORDER BY every row's frame is its whole partition.
    ('win_whole', True, 'iifssnnddi', f"""
        SELECT id, count(*) OVER w, sum(tip) OVER w, min(vendor COLLATE "C") OVER w,
               max(vendor COLLATE "C") OVER w, avg(big) OVER w, sum(fare) OVER w,
               min(fare) OVER w, max(fare) OVER w, count(vendor) OVER w
        FROM trip {FINITE}
        WINDOW w AS (PARTITION BY passengers)
        ORDER BY id"""),
    # ROWS frames: offsets on both sides, frames that exclude the current
    # row, reach the partition's edges, or are always empty.
    ('win_rows', True, 'iifdtifdfnini', f"""
        SELECT id,
          sum(passengers) OVER (w ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING),
          sum(tip) OVER (w ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING),
          max(fare) OVER (w ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING),
          {EPOCH.format('min(pickup_ts) OVER (w ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)')},
          count(tip) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
          avg(tip) OVER (w ROWS BETWEEN CURRENT ROW AND CURRENT ROW),
          first_value(fare) OVER (w ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING),
          last_value(tip) OVER (w ROWS BETWEEN 2 PRECEDING AND 2 PRECEDING),
          avg(big) OVER (w ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING),
          max(passengers) OVER (w ROWS BETWEEN 5 FOLLOWING AND 7 FOLLOWING),
          sum(fare) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
          count(*) OVER (w ROWS BETWEEN 2 FOLLOWING AND 1 FOLLOWING)
        FROM trip {FINITE}
        WINDOW w AS (PARTITION BY vendor ORDER BY id)
        ORDER BY id"""),
    # RANGE frames over peers (passengers DESC NULLS FIRST).
    ('win_range', True, 'infiiifii', f"""
        SELECT id,
          sum(big) OVER (w RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),
          max(tip) OVER (w RANGE BETWEEN CURRENT ROW AND CURRENT ROW),
          count(*) OVER (w RANGE BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
          last_value(passengers) OVER w,
          first_value(passengers) OVER (w RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),
          min(tip) OVER (w RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),
          sum(passengers) OVER (w RANGE BETWEEN CURRENT ROW AND CURRENT ROW),
          rank() OVER w
        FROM trip {FINITE}
        WINDOW w AS (PARTITION BY vendor ORDER BY passengers DESC)
        ORDER BY id"""),
    # GROUPS frames over peers (passengers, NULLs last): offsets count peer
    # groups, frames before, around and after the row's group, empty frames,
    # an offset past int4 and edges at the partition's first and last group.
    ('win_groups', True, 'iiiddfiiinii', f"""
        SELECT id,
          sum(passengers) OVER (w GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW),
          count(*) OVER (w GROUPS BETWEEN 1 FOLLOWING AND 2 FOLLOWING),
          max(fare) OVER (w GROUPS BETWEEN 2 PRECEDING AND 1 PRECEDING),
          min(fare) OVER (w GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING),
          sum(tip) OVER (w GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING),
          count(tip) OVER (w GROUPS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),
          last_value(passengers) OVER (w GROUPS BETWEEN CURRENT ROW AND 1 FOLLOWING),
          first_value(passengers) OVER (w GROUPS BETWEEN 2 PRECEDING AND CURRENT ROW),
          avg(big) OVER (w GROUPS BETWEEN UNBOUNDED PRECEDING AND 1 FOLLOWING),
          count(*) OVER (w GROUPS BETWEEN 3000000000 PRECEDING AND CURRENT ROW),
          sum(passengers) OVER (w GROUPS BETWEEN 2 FOLLOWING AND 1 FOLLOWING)
        FROM trip {FINITE}
        WINDOW w AS (PARTITION BY vendor ORDER BY passengers)
        ORDER BY id"""),
    # GROUPS over one partition ordered DESC (NULLs first).
    ('win_groups_desc', True, 'iini', """
        SELECT id,
          count(*) OVER (v GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING),
          sum(big) OVER (v GROUPS 1 PRECEDING),
          min(id) OVER (v GROUPS BETWEEN CURRENT ROW AND CURRENT ROW)
        FROM trip
        WINDOW v AS (ORDER BY passengers DESC)
        ORDER BY id"""),
    # LAG / LEAD with offsets 0, 1, 2, 3 and one past every partition,
    # literal and per-row defaults; NTILE's count from each partition's
    # first row (NULL there gives NULL).
    ('win_offsets', True, 'ifditiiisfi', f"""
        SELECT id, lag(tip) OVER w, lead(fare, 2) OVER w, lag(id, 1, -1) OVER w,
               {EPOCH.format('lead(pickup_ts) OVER w')}, lag(passengers, 0) OVER w,
               lead(passengers, 100, 7) OVER w, lag(big, 3) OVER w, lead(vendor) OVER w,
               lag(tip, 1, tip) OVER w, ntile(passengers) OVER w
        FROM trip
        WINDOW w AS (PARTITION BY vendor ORDER BY id)
        ORDER BY id"""),
    # Single-row partitions.
    ('win_single', True, 'iiffiifii', """
        SELECT id, rank() OVER w, percent_rank() OVER w, cume_dist() OVER w,
               ntile(2) OVER w, lag(id) OVER w, sum(tip) OVER w, count(*) OVER w,
               row_number() OVER w
        FROM trip
        WINDOW w AS (PARTITION BY id ORDER BY tip)
        ORDER BY id"""),
    # Float64 ordering keys: NaN above Infinity, -0 and 0 peers, NULLs first
    # under DESC; no PARTITION BY (one partition).
    ('win_float_keys', True, 'iiii', """
        SELECT id, rank() OVER w, dense_rank() OVER w, count(*) OVER w
        FROM trip
        WINDOW w AS (ORDER BY tip DESC)
        ORDER BY id"""),
    # An empty input.
    ('win_empty', True, 'iif', """
        SELECT id, row_number() OVER (ORDER BY id), sum(tip) OVER ()
        FROM trip WHERE id < 0 ORDER BY id"""),
    # 1e308 + 1.5e308: a running sum of finite values overflows (22003),
    # through the scan and through a bounded ROWS frame.
    ('win_sum_overflow', True, 'if', """
        SELECT id, sum(tip) OVER (ORDER BY id) FROM trip WHERE id >= 1031 ORDER BY id"""),
    ('win_sum_overflow_rows', True, 'if', """
        SELECT id, sum(tip) OVER (ORDER BY id ROWS BETWEEN CURRENT ROW AND 1 FOLLOWING)
        FROM trip WHERE id >= 1031 ORDER BY id"""),
    ('win_ntile_zero', True, 'ii', """
        SELECT id, ntile(0) OVER () FROM trip ORDER BY id"""),
    # RANGE frames with offsets, one WINDOW per ordering key (the native
    # program stacks them in this order).
    ('win_range_offsets', True, 'iifiiiiii', """
        SELECT id,
          count(*) OVER (PARTITION BY vendor ORDER BY passengers
                         RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING),
          sum(tip) OVER (PARTITION BY vendor ORDER BY passengers DESC
                         RANGE BETWEEN 2 PRECEDING AND CURRENT ROW),
          count(*) OVER (ORDER BY fare RANGE BETWEEN 1.5 PRECEDING AND 0.25 FOLLOWING),
          min(id) OVER (ORDER BY tip DESC RANGE BETWEEN 0.5 PRECEDING AND 'Infinity' FOLLOWING),
          count(*) OVER (ORDER BY pickup_ts RANGE BETWEEN '1 hour' PRECEDING AND '30 minutes' FOLLOWING),
          max(id) OVER (ORDER BY pickup_ts DESC RANGE BETWEEN '2 days' PRECEDING AND '1 day' PRECEDING),
          count(*) OVER (ORDER BY ride RANGE BETWEEN '10 minutes' PRECEDING AND CURRENT ROW),
          count(*) OVER (ORDER BY big RANGE BETWEEN 9223372036854775807 PRECEDING AND 1000 FOLLOWING)
        FROM trip WHERE id < 1040
        ORDER BY id"""),
    ('win_range_float_keys', True, 'iiii', """
        SELECT id,
          count(*) OVER (ORDER BY tip RANGE BETWEEN 'Infinity' PRECEDING AND 1 FOLLOWING),
          min(id) OVER (ORDER BY tip RANGE BETWEEN CURRENT ROW AND 'Infinity' FOLLOWING),
          count(*) OVER (ORDER BY tip DESC RANGE BETWEEN 0 FOLLOWING AND 2 FOLLOWING)
        FROM trip ORDER BY id"""),
    # Decimal offsets between two key units (fare is numeric(15,2)): a
    # FOLLOWING start or PRECEDING end excludes the row's own key.
    ('win_range_decimal_fractions', True, 'iiiiii', """
        SELECT id,
          count(*) OVER (ORDER BY fare RANGE BETWEEN 0.005 FOLLOWING AND 1.004 FOLLOWING),
          count(*) OVER (ORDER BY fare RANGE BETWEEN 2.505 PRECEDING AND 0.001 PRECEDING),
          min(id) OVER (ORDER BY fare DESC RANGE BETWEEN 0.375 FOLLOWING AND 3 FOLLOWING),
          max(id) OVER (ORDER BY fare DESC RANGE BETWEEN 3 PRECEDING AND 0.375 PRECEDING),
          count(*) OVER (ORDER BY fare RANGE BETWEEN 0.375 PRECEDING AND 0.375 FOLLOWING)
        FROM trip WHERE id < 1040
        ORDER BY id"""),
    # Calendar months: PostgreSQL's timestamp +/- interval over pickup_ts
    # (17 days apart), a month as 30 days over the ride interval.
    ('win_range_calendar', True, 'iiiii', """
        SELECT id,
          count(*) OVER (PARTITION BY vendor ORDER BY pickup_ts
                         RANGE BETWEEN '1 month' PRECEDING AND '1 month 2 days' FOLLOWING),
          max(id) OVER (PARTITION BY vendor ORDER BY pickup_ts
                        RANGE BETWEEN '10 days' FOLLOWING AND '2 months -20 days 01:00' FOLLOWING),
          min(id) OVER (ORDER BY pickup_ts DESC RANGE BETWEEN '2 months -20 days' PRECEDING AND CURRENT ROW),
          count(*) OVER (ORDER BY ride RANGE BETWEEN '1 month -29 days' PRECEDING AND CURRENT ROW)
        FROM trip ORDER BY id"""),
    ('win_range_negative', True, 'ii', """
        SELECT id, count(*) OVER (ORDER BY passengers RANGE BETWEEN -1 PRECEDING AND CURRENT ROW)
        FROM trip ORDER BY id"""),
]
