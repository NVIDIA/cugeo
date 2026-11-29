SELECT id, EXTRACT(JULIAN FROM day) AS j, date_part('julian', day) AS dj FROM shapes ORDER BY id
