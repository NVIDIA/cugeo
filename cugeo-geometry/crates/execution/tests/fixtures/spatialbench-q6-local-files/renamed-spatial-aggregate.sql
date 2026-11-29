-- Isomorphic Q6: renamed relations, fields, aliases, and predicate order
SELECT
   r.region_id, r.label,
   COUNT(j.journey_id) AS starts, AVG(j.length_exact) AS mean_length,
   AVG(j.ended_at - j.started_at) AS mean_elapsed
FROM journey j, region r
WHERE ST_Within(ST_GeomFromWKB(j.origin_wkb), ST_GeomFromWKB(r.area_wkb))
  AND ST_Intersects(ST_GeomFromText('POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, -112.2110 35.3197, -112.2110 34.4197))'), ST_GeomFromWKB(r.area_wkb))
GROUP BY r.region_id, r.label
ORDER BY starts DESC, r.region_id ASC
