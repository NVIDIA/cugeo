SELECT id, ST_IsEmpty(CASE WHEN w > 0 THEN NULL::geometry ELSE NULL END) AS e FROM shapes ORDER BY id
