-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT zz.z_zonekey, COUNT(*) AS pickups_near
FROM zone zz JOIN trip tr ON ST_DWithin(ST_GeomFromWKB(tr.t_dropoffloc), ST_GeomFromWKB(zz.z_boundary), 0.002)
GROUP BY zz.z_zonekey
ORDER BY pickups_near DESC, zz.z_zonekey ASC
LIMIT 50
