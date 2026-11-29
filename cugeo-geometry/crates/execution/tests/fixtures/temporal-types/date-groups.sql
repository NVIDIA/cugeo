SELECT dt, count(*) AS n, min(dt + 1), max(ts), min(tsm) FROM tt GROUP BY dt
