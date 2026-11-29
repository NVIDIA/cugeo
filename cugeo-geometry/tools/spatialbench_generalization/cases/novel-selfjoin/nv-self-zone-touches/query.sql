-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Counties adjacent to Coconino County
SELECT z.z_name
FROM zone z JOIN zone c ON ST_Touches(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(c.z_boundary))
WHERE c.z_name = 'Coconino County' AND z.z_subtype = 'county'
ORDER BY z.z_name
