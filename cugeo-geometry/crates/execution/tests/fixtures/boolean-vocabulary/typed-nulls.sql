SELECT id, ST_IsEmpty(NULL::geometry) AS e, NULL::geometry IS NULL AS g, CASE WHEN b THEN NULL::text END AS t, NULL::timestamp AS ts FROM vals
