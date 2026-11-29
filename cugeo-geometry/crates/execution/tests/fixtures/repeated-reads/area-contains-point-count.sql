SELECT a.id, a.label, count(*) AS n FROM rr a JOIN rr p ON ST_Contains(ST_GeomFromWKB(a.area), ST_GeomFromWKB(p.pt)) GROUP BY a.id, a.label
