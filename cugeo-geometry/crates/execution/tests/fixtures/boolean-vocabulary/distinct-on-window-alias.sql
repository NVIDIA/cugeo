SELECT DISTINCT ON (b) b, id, row_number() OVER (ORDER BY id) AS rn FROM vals ORDER BY b NULLS FIRST, rn DESC
