SELECT id, ST_ConvexHull(ST_GeomFromWKB(geom)) AS g FROM shapes
