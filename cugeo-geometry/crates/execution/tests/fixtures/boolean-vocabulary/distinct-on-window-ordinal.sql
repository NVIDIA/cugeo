SELECT DISTINCT ON (2) id, row_number() OVER (ORDER BY id) AS rn FROM vals ORDER BY 2
