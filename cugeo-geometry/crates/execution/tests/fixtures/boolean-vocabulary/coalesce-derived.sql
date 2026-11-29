SELECT id, COALESCE(i8, x) AS c FROM (SELECT id, i8, 10 / (id - 1) AS x FROM vals) d
