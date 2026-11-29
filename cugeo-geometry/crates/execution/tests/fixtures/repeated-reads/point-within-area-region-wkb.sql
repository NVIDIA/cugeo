SELECT p.id, p.k, a.id AS area_id, a.label, a.area FROM rr p JOIN rr a ON ST_Within(ST_GeomFromWKB(p.pt), ST_GeomFromWKB(a.area))
