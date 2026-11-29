SELECT id % 3 AS k, count(*) AS n, count(geom) AS g, count(ST_GeomFromWKB(geom)) AS d, count(*) > 4 AS big, min(id) IS NULL AS m FROM pts GROUP BY id % 3
