SELECT k, count(*) FROM qa GROUP BY k HAVING sum(a) / (count(*) - 2) >= 0 AND count(*) <> 2
