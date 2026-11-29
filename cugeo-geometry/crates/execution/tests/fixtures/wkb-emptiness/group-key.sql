SELECT ST_IsEmpty(ST_GeomFromWKB(geom)) AS e, count(*) AS n, min(id) AS lo FROM geoms GROUP BY 1
