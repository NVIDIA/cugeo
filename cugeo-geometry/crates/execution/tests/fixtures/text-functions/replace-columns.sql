SELECT id, replace(a, s, r) AS r1, replace(a, s, 'Z') AS r2, replace('banana', s, r) AS r3, replace(a, 'an', r) AS r4, replace(s, s, r) AS r5, replace(b, c, s) AS r6 FROM texts
