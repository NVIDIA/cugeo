SELECT tsn, count(*) AS n, min(dt) FROM tt GROUP BY tsn
