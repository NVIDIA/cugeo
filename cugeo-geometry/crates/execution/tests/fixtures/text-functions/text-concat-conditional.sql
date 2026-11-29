SELECT id, CASE WHEN n > 5 THEN a || '+' ELSE b || '-' END AS v, COALESCE(a || b, c || '!', 'none') AS w, (a || b) = 'helloworld' AS eq, a || b IS NULL AS absent FROM texts
