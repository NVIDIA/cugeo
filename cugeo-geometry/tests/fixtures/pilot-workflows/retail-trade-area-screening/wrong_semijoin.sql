-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT (c.parcel_id / 250)::text AS submarket, count(*)::bigint AS parcel_count, ST_Union(c.geom) AS geom
FROM retail_candidates c JOIN retail_transit_access t ON ST_Intersects(c.geom, t.geom)
WHERE EXISTS (SELECT 1 FROM retail_frontage f WHERE ST_Intersects(c.geom, f.geom))
  AND NOT EXISTS (SELECT 1 FROM retail_competitors k WHERE ST_Intersects(c.geom, k.geom))
GROUP BY (c.parcel_id / 250)::text
