SELECT k, ST_Envelope(ST_Collect(ST_MakePoint(x, y))) AS g FROM (SELECT CASE WHEN payload IN ('a', 'e') THEN 1 ELSE 2 END AS k, x, y FROM ordinates WHERE payload IN ('a', 'e', 'b')) q GROUP BY k
