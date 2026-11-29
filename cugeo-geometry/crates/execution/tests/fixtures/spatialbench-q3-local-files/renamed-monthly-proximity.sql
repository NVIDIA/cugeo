-- Isomorphic Q3 through unrelated relation, field, and output names
SELECT
   DATE_TRUNC('month', j.started_at) AS calendar_bucket,
   COUNT(j.journey_id) AS ride_tally,
   AVG(j.length_exact) AS mean_length,
   AVG(j.finished_at - j.started_at) AS mean_elapsed,
   AVG(j.cost_exact) AS mean_cost
FROM journey j
WHERE ST_DWithin(
   ST_GeomFromWKB(j.origin_blob),
   ST_GeomFromText('POLYGON((-111.6160 35.0047, -111.6160 34.7347, -111.9060 34.7347, -111.9060 35.0047, -111.6160 35.0047))'),
   0.0450)
GROUP BY calendar_bucket
ORDER BY calendar_bucket
