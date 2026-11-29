SELECT ST_SRID(ST_GeomFromWKB(geom)) AS s, count(*) AS n, min(ST_AsBinary(ST_GeomFromWKB(geom))) AS lo, max(ST_AsEWKB(ST_GeomFromWKB(geom), 'XDR')) AS hi FROM points GROUP BY s
