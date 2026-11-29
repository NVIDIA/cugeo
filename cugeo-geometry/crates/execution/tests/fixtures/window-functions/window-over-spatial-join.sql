SELECT wz.zid, wt.id, ROW_NUMBER() OVER (PARTITION BY wz.zid ORDER BY wt.id),
       COUNT(*) OVER (PARTITION BY wz.zid), SUM(wt.x) OVER (PARTITION BY wt.g ORDER BY wz.zid, wt.id)
FROM wt JOIN wz ON ST_Within(ST_GeomFromWKB(wt.pt), ST_GeomFromWKB(wz.boundary))
