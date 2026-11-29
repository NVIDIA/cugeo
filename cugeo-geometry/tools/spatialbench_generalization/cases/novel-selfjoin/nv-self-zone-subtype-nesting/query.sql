-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Counties containing the most microhoods (Arizona)
SELECT c.z_zonekey, c.z_name, COUNT(*) AS microhoods
FROM zone c JOIN zone m ON ST_Within(ST_GeomFromWKB(m.z_boundary), ST_GeomFromWKB(c.z_boundary))
WHERE c.z_subtype = 'county' AND m.z_subtype = 'microhood' AND c.z_region = 'US-AZ'
GROUP BY c.z_zonekey, c.z_name
ORDER BY microhoods DESC, c.z_zonekey ASC
