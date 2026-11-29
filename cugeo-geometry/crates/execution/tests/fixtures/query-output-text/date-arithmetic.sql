SELECT id, d + 1 AS next, d - 1 AS prev, d::timestamp AS at FROM dates WHERE id BETWEEN 1 AND 13 ORDER BY id
