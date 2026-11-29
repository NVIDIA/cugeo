-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Same semantics through unrelated relation/field/output names and reordered
-- aggregate/projection lineage.
SELECT
   a.district_label AS label_out,
   COUNT(r.ride_id) AS trip_total,
   a.district_id AS key_out,
   AVG(r.meters) AS exact_mean,
   AVG(r.finish_ms - r.begin_ms) AS elapsed_mean
FROM areas a LEFT JOIN rides r
  ON ST_Within(ST_GeomFromWKB(r.origin_blob), ST_GeomFromWKB(a.footprint_blob))
GROUP BY a.district_id, a.district_label
ORDER BY elapsed_mean DESC NULLS LAST, a.district_id ASC
LIMIT 100
