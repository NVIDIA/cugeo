WITH picked AS (SELECT t.t_tripkey AS tk, z.z_zonekey AS zk, t.t_pickuploc AS pg
  FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)))
SELECT b.b_buildingkey, ST_Distance(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(picked.pg)) AS d
FROM building b JOIN picked ON ST_KNN(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(picked.pg), 2, FALSE)
