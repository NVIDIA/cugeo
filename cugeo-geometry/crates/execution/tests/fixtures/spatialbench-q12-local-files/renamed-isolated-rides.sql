-- Isomorphic Q12 over unrelated nullable and physically reordered sources/results.
WITH ride_points AS (
   SELECT ride_ref, ST_GeomFromWKB(origin_blob) AS query_shape
   FROM ride_log
),
     footprints AS (
        SELECT ST_GeomFromWKB(footprint_blob) AS target_shape
        FROM structure_dim
     ),
     neighborhood AS (
        SELECT
           r.ride_ref,
           ST_Distance(r.query_shape, f.target_shape) AS edge_gap
        FROM ride_points r JOIN footprints f
          ON ST_KNN(r.query_shape, f.target_shape, 3, FALSE)
     )
SELECT
   AVG(edge_gap) AS isolation_score,
   ride_ref AS journey_identifier
FROM neighborhood
GROUP BY ride_ref
ORDER BY isolation_score DESC, ride_ref ASC
LIMIT 37
