SELECT t, count(*) AS n FROM vals GROUP BY t HAVING bool_and(b) IS NOT TRUE AND bool_or(c) IS NOT UNKNOWN
