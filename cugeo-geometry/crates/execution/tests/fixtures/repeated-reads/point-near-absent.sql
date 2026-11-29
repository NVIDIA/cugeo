SELECT count(*) AS n FROM rr p WHERE ST_DWithin(ST_GeomFromWKB(p.pt), (SELECT ST_GeomFromWKB(q.pt) FROM rr q WHERE q.id = 5000000000), 1.0)
