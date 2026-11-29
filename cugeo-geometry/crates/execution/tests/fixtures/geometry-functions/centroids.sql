SELECT id, ST_X(ST_Centroid(ST_GeomFromWKB(geom))) AS x, ST_Y(ST_Centroid(ST_GeomFromWKB(geom))) AS y, ST_IsEmpty(ST_Centroid(ST_GeomFromWKB(geom))) AS e FROM shapes ORDER BY id
