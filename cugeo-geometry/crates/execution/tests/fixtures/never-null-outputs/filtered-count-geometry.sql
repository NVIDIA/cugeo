SELECT count(ST_GeomFromWKB(geom)) AS d FROM pts WHERE ST_Intersects(ST_GeomFromWKB(geom), ST_GeomFromText('POLYGON ((0 0, 5 0, 5 5, 0 5, 0 0))'))
