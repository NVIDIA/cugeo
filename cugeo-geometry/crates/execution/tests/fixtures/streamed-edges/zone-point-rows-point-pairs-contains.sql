-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT a.t_tripkey, b.t_tripkey, ST_Contains(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(b.t_pickuploc)) AS contains FROM trip a JOIN trip2 b ON ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(b.t_pickuploc), 1.0) ORDER BY a.t_tripkey, b.t_tripkey, contains;
