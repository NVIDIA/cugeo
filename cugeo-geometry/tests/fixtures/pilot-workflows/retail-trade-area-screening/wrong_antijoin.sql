-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT (r.parcel_id / 250)::text AS submarket, count(*)::bigint AS parcel_count, ST_Union(r.geom) AS geom
FROM retail_near_roads r JOIN retail_competitors k ON NOT ST_Intersects(r.geom, k.geom)
GROUP BY (r.parcel_id / 250)::text
