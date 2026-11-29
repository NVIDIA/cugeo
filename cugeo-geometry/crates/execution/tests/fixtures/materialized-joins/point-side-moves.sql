WITH picked AS (SELECT t.t_tripkey AS tk, z.z_zonekey AS zk, t.t_pickuploc AS pg
  FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)))
SELECT d.t_tripkey, COUNT(*) AS n
FROM trip d JOIN picked ON ST_DWithin(ST_GeomFromWKB(d.t_dropoffloc), ST_GeomFromWKB(picked.pg), 0.5)
GROUP BY d.t_tripkey
ORDER BY d.t_tripkey
