SELECT id, ST_Area(ST_GeomFromWKB(geom)) AS a, ST_Y(ST_Centroid(ST_GeomFromWKB(geom))) AS cy FROM shapes ORDER BY a DESC NULLS LAST, id LIMIT 6
