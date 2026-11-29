SELECT p.id, count(z.geom) AS g, count(ST_GeomFromWKB(z.geom)) AS d FROM pts p LEFT JOIN zns z ON ST_Intersects(ST_GeomFromWKB(p.geom), ST_GeomFromWKB(z.geom)) GROUP BY p.id
