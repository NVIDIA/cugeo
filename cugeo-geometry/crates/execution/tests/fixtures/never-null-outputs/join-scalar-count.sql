SELECT count(ST_GeomFromWKB(z.geom)) AS d, count(p.geom) AS g FROM pts p JOIN zns z ON ST_Within(ST_GeomFromWKB(p.geom), ST_GeomFromWKB(z.geom))
