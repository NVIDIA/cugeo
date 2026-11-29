SELECT id, 1.0 / w AS r, FLOOR(w) AS f FROM shapes WHERE w <> 0 ORDER BY id
