-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- A Geometry ORDER BY key: PostgreSQL orders geometries by the geometry btree operator class (EMPTY first, the box center's Hilbert hash, then the serialized geometry); the trip key breaks ties.
SELECT t.t_tripkey
FROM trip t
ORDER BY ST_GeomFromWKB(t.t_pickuploc), t.t_tripkey
LIMIT 10
