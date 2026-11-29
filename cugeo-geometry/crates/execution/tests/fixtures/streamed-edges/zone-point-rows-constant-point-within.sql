-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_tripkey, ST_Within(ST_GeomFromText('POINT(-111.7 35.0)'), ST_GeomFromWKB(t.t_pickuploc)) AS within FROM trip t ORDER BY t.t_tripkey, within;
