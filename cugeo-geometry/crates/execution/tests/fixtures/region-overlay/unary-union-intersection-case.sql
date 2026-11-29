-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
WITH i AS (SELECT a.id, ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromText('POLYGON((1 0,5 0,5 6,1 6,1 0))')) AS g FROM ra a) SELECT id, CASE WHEN ST_GeometryType(g) = 'ST_GeometryCollection' THEN ST_UnaryUnion(ST_CollectionExtract(g, 3)) ELSE g END AS g, ST_Area(CASE WHEN ST_GeometryType(g) = 'ST_GeometryCollection' THEN ST_UnaryUnion(ST_CollectionExtract(g, 3)) ELSE g END) FROM i ORDER BY id
