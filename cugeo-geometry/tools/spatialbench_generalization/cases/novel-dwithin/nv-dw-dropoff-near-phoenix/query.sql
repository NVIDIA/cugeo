-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Dropoffs within ~11 km of downtown Phoenix
SELECT COUNT(*) AS dropoffs
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromText('POINT (-112.0740 33.4484)'), 0.1)
