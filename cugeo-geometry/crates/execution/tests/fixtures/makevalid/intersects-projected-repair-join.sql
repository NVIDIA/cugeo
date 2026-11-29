WITH r AS (SELECT s.id, s.owner, ST_MakeValid(ST_GeomFromWKB(s.g)) AS g FROM shapes s) SELECT r.id, r.owner, p.id FROM r JOIN probes p ON ST_Intersects(r.g, ST_GeomFromWKB(p.g))
