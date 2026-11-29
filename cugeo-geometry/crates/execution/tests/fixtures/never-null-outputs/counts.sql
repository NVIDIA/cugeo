SELECT count(*) AS n, count(id) AS i, count(label) AS l, count(x) AS x, count(geom) AS g, count(ST_GeomFromWKB(geom)) AS d, count(x > 4) AS c FROM pts
