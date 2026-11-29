-- Isomorphic Q5 through unrelated relations, fields, physical order, and output order
SELECT
   ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(j.destination_blob))))) AS geographic_spread,
   COUNT(*) AS ride_total,
   a.label_text AS account_label,
   DATE_TRUNC('month', j.started_at) AS month_bucket,
   a.account_id AS account_id
FROM journey j JOIN rider_dim a ON j.account_ref = a.account_id
GROUP BY a.account_id, a.label_text, month_bucket
HAVING ride_total > 5
ORDER BY geographic_spread DESC, a.account_id ASC, month_bucket ASC
LIMIT 100
