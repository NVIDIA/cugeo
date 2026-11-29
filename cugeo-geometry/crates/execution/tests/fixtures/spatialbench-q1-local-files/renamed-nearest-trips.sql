-- Isomorphic Q1 through unrelated relation, field, and output names
SELECT
   j.ride_key AS ride_id,
   ST_X(ST_GeomFromWKB(j.origin_wkb)) AS origin_x,
   ST_Y(ST_GeomFromWKB(j.origin_wkb)) AS origin_y,
   j.started_at AS departed_at,
   ST_Distance(ST_GeomFromWKB(j.origin_wkb), ST_GeomFromText('POINT (-111.7610 34.8697)')) AS center_gap
FROM journey j
WHERE ST_DWithin(
   ST_GeomFromWKB(j.origin_wkb),
   ST_GeomFromText('POINT (-111.7610 34.8697)'),
   0.45)
ORDER BY center_gap ASC, j.ride_key ASC
LIMIT 100
