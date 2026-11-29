SELECT a.key, b.key AS other, ST_IsEmpty(ST_GeomFromWKB(a.geom)) AS e FROM zns a JOIN zns b ON a.key < b.key AND ST_Intersects(ST_GeomFromWKB(a.geom), ST_GeomFromWKB(b.geom))
