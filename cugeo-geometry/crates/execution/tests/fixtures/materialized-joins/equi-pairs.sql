WITH located AS (SELECT z.z_zonekey AS zk, b.b_buildingkey AS bk, b.b_boundary AS bg
  FROM zone z JOIN building b ON ST_Intersects(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary)) WHERE z.z_region = 'AZ')
, picked AS (SELECT t.t_tripkey AS tk, z.z_zonekey AS zk, t.t_pickuploc AS pg
  FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)))
SELECT located.zk, COUNT(*) AS n
FROM located JOIN picked ON located.zk = picked.zk
GROUP BY located.zk
ORDER BY located.zk
