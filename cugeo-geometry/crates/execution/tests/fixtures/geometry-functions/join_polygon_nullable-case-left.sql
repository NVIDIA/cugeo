WITH picked AS (
  SELECT id AS key, payload, geom AS raw FROM join_polygon_nullable WHERE id <= 3
), selector AS (
  SELECT CASE WHEN id = 4 THEN 1 ELSE id END AS key FROM join_polygon_nullable WHERE id <= 4
), geometry_source AS (
  SELECT id AS key, geom FROM join_polygon_nullable WHERE id <= 3 AND id <> 2
)
SELECT p.key, p.payload, CASE WHEN p.key = 1 THEN ST_Centroid(ST_GeomFromWKB(g.geom))
  WHEN p.key = 2 THEN ST_GeomFromWKB(p.raw) ELSE ST_GeomFromWKB(g.geom) END AS geom
FROM picked p JOIN selector s ON p.key = s.key
LEFT JOIN geometry_source g ON p.key = g.key
