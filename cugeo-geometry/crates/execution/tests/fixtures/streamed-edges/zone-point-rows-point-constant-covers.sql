-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_tripkey FROM trip t WHERE ST_Covers(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT(-111.7 35.0)')) ORDER BY t.t_tripkey;
