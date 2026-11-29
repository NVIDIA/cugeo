SELECT ST_SRID(ST_GeomFromWKB(geom)) AS s, count(*) AS n, count(ST_AsBinary(ST_GeomFromWKB(geom))) AS b FROM shapes GROUP BY s
