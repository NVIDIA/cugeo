-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare trip.t_pickuploc Point
-- declare trip.t_dropoffloc Point
SELECT COUNT(*) AS n FROM trip a JOIN trip b ON ST_Touches(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(b.t_dropoffloc));
