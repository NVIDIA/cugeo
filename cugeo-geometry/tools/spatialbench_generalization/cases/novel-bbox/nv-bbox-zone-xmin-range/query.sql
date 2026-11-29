-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Zones whose bounding box starts inside a lon band
SELECT COUNT(*) AS zones
FROM zone z
WHERE ST_XMin(ST_GeomFromWKB(z.z_boundary)) > -112.0 AND ST_XMax(ST_GeomFromWKB(z.z_boundary)) < -111.0
