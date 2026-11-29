SELECT MIN(a.pt) AS first_pt FROM rr p JOIN rr a ON ST_Within(ST_GeomFromWKB(p.pt), ST_GeomFromWKB(a.area))
