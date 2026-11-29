SELECT id, CASE WHEN i4 > 0 THEN d / i4 END AS a, CASE WHEN b THEN d / 3 ELSE NULL END AS b, COALESCE(d / 7, NULL) AS c, NULL::numeric AS n, d / 4 + NULL AS s FROM vals
