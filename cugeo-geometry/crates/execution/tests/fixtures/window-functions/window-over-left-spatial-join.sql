SELECT wz.zid, wt.id, COUNT(wt.id) OVER (PARTITION BY wz.zid)
FROM wz LEFT JOIN wt ON ST_Within(ST_GeomFromWKB(wt.pt), ST_GeomFromWKB(wz.boundary))
