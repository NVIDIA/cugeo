SELECT id, GREATEST(n1, n2, n3) AS g, LEAST(n1, n2, n3) AS l, GREATEST(n3, n2, n1) AS h, LEAST(n3, n2, n1) AS k FROM wide
