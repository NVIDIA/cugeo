-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT p.p_id, COUNT(*) AS sensors_near
FROM sensors s JOIN parcels p ON ST_DWithin(ST_GeomFromWKB(s.s_loc), ST_GeomFromWKB(p.p_shape), 50.0)
GROUP BY p.p_id
ORDER BY sensors_near DESC, p.p_id ASC
LIMIT 50
