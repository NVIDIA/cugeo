SELECT a.id AS a, b.id AS b FROM flat a JOIN flat b ON ST_Intersects(ST_GeomFromWKB(a.geom), ST_GeomFromWKB(b.geom))
