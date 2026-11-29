SELECT ST_AsEWKT(ST_GeomFromWKB(p.geom), 1) AS t, count(*) AS n, min(p.id) AS first FROM points p GROUP BY 1
