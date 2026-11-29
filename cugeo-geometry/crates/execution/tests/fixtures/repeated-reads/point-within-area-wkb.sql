SELECT p.id, a.id AS area_id, a.pt FROM rr p JOIN rr a ON ST_Within(ST_GeomFromWKB(p.pt), ST_GeomFromWKB(a.area))
