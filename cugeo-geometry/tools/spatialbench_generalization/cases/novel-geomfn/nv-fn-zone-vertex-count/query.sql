-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Most complex zone boundaries
SELECT z.z_zonekey, ST_NPoints(ST_GeomFromWKB(z.z_boundary)) AS vertices
FROM zone z
ORDER BY vertices DESC, z.z_zonekey ASC
LIMIT 10
