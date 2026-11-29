-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Largest zones by planar area
SELECT z.z_zonekey, z.z_name, ST_Area(ST_GeomFromWKB(z.z_boundary)) AS area
FROM zone z
ORDER BY area DESC, z.z_zonekey ASC
LIMIT 20
