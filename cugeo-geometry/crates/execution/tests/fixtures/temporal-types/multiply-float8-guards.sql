SELECT id, CASE WHEN id = 1 THEN f * f ELSE 0::float8 END, id <> 1 OR f * f > 0, id = 1 AND f * f > 0 FROM tx
