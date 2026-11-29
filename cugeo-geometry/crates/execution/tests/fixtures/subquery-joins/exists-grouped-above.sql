SELECT o.k, count(*) AS n FROM so o WHERE EXISTS (SELECT 1 FROM sr r WHERE ST_Within(ST_GeomFromWKB(o.g), ST_GeomFromWKB(r.boundary))) GROUP BY o.k
