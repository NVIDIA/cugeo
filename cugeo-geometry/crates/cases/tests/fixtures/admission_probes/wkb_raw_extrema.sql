-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT MIN(t_pickuploc) AS lo, MAX(t_pickuploc) AS hi
FROM trip
WHERE ST_Y(ST_GeomFromWKB(t_pickuploc, 0)) < 3
