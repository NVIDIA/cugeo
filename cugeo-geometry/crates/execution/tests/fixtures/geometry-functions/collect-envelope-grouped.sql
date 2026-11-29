SELECT id % 4 AS k, ST_Envelope(ST_Collect(ST_GeomFromWKB(geom))) AS g, COUNT(*) AS n FROM flat GROUP BY id % 4
