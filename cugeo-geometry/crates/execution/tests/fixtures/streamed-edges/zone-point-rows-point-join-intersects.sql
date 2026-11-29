-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT a.t_tripkey, b.t_tripkey FROM trip a JOIN trip2 b ON ST_Intersects(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(b.t_pickuploc)) ORDER BY a.t_tripkey, b.t_tripkey;
