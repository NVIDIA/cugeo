-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pickups inside an envelope built with ST_MakeEnvelope
SELECT COUNT(*) AS trips
FROM trip t
WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_MakeEnvelope(-114.8, 31.3, -109.0, 37.0))
