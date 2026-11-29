-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

CREATE TEMP VIEW redevelopment_wrong_join AS
SELECT d.parcel_id, d.geom
FROM redevelopment_developable d
JOIN redevelopment_station_buffers t ON ST_Intersects(d.geom, t.geom)
WHERE NOT ST_IsEmpty(d.geom);
