WITH s AS (SELECT id, k, pt FROM rr WHERE label = 'r2') SELECT a.id, b.id AS other FROM s a JOIN s b ON a.k = b.k AND a.id < b.id AND ST_DWithin(ST_GeomFromWKB(a.pt), ST_GeomFromWKB(b.pt), 2.0)
