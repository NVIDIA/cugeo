SELECT min(b) AS lo, max(b) AS hi, count(*) AS n FROM blobs WHERE ST_X(ST_GeomFromWKB(geom)) > 2
