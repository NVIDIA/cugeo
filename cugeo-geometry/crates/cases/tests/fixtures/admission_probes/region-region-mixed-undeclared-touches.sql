-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT bu.b_buildingkey, z.z_zonekey FROM zone z JOIN building bu ON ST_Touches(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(bu.b_boundary)) AND bu.b_buildingkey > z.z_zonekey;
