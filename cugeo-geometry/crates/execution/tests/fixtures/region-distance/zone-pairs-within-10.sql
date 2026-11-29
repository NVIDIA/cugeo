SELECT a.z_id AS a_id, c.z_id AS c_id, ST_Distance(ST_GeomFromWKB(a.z_geom), ST_GeomFromWKB(c.z_geom)) AS d
FROM zones a JOIN zones c
  ON a.z_id < c.z_id
 AND ST_DWithin(ST_GeomFromWKB(a.z_geom), ST_GeomFromWKB(c.z_geom), 10)
ORDER BY a_id, c_id
