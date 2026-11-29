SELECT id, rank() OVER (ORDER BY ST_GeomFromWKB(geom)) AS k, row_number() OVER (ORDER BY ST_GeomFromWKB(geom) DESC, id) AS r FROM lines ORDER BY id
