SELECT count(*) AS n, count(geom) AS g, count(ST_GeomFromWKB(geom)) AS d FROM zns
