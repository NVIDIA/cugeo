WITH d AS (SELECT id, i8, 10 / (id - 1) AS x FROM vals) SELECT id, COALESCE(i8, x) AS c FROM d WHERE COALESCE(i8, x) > 0
