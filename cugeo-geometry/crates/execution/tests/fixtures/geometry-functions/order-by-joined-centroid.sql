SELECT a.id AS a, b.id AS b FROM shapes a JOIN plain b ON a.id = b.id + 1 ORDER BY ST_Centroid(ST_GeomFromWKB(b.geom)) DESC, a.id
