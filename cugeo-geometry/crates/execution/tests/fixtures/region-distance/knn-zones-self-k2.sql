WITH nn AS (
  SELECT a.z_id AS id, ST_Distance(ST_GeomFromWKB(a.z_geom), ST_GeomFromWKB(c.z_geom)) AS d
  FROM zones a JOIN zones c ON ST_KNN(ST_GeomFromWKB(a.z_geom), ST_GeomFromWKB(c.z_geom), 2, FALSE)
  WHERE a.z_id <> c.z_id
)
SELECT id, AVG(d) AS nearest_other
FROM nn
GROUP BY id
ORDER BY nearest_other DESC, id ASC
