-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH x AS (SELECT 'SRID=4326;POINT(1.852 10.529)'::geography p,'SRID=4326;MULTILINESTRING((1.852 10.673,1.706 10.673),(1.998 10.383,1.998 10.529))'::geography g)
SELECT json_build_object('server',current_setting('server_version'),
 'postgis',split_part(postgis_full_version(),' [EXTENSION]',1),'geos',postgis_geos_version(),
 'proj',split_part(postgis_proj_version(),' ',1),
 'point_ewkb',encode(ST_AsEWKB(p::geometry),'hex'),'shape_ewkb',encode(ST_AsEWKB(g::geometry),'hex'),
 'radius',15950,'distance',ST_Distance(p,g),'within',ST_DWithin(p,g,15950)) FROM x;
