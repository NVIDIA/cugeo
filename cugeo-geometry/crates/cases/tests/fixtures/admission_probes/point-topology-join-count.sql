-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) FROM trip a JOIN trip b ON ST_CoveredBy(ST_GeomFromWKB(a.t_dropoffloc), ST_GeomFromWKB(b.t_pickuploc));
