SELECT id, i4::text = i8::text AS a, CASE WHEN b THEN i4::text ELSE t END AS c, COALESCE(i4::text, t) AS d, i4::text IS NULL AS e, '4' = (i8 % 7)::text AS f FROM vals
