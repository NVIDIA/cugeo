-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

CREATE TEMP VIEW redevelopment_wrong_undissolved AS
SELECT zone_type::text AS zone_group, zone_type, geom
FROM redevelopment_fragments
WHERE NOT ST_IsEmpty(geom);
