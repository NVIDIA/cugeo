SELECT ST_AsText(ST_GeomFromWKB(s.geom), 0) AS t, count(*) AS n FROM shapes s GROUP BY ST_AsText(ST_GeomFromWKB(s.geom), 0)
