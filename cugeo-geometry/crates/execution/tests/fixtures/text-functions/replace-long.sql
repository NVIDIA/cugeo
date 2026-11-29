SELECT id, replace(l, 'aa', 'b') AS r1, replace(l, 'ab', '') AS r2, replace(l, 'ï', 'i') AS r3, replace(l, '  ', ' ') AS r4, replace(l, '', 'x') AS r5, replace(l, 'a', NULL) AS r6 FROM longs
