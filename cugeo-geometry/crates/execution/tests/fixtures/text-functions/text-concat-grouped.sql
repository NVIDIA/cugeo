SELECT a || b AS k, count(*) AS n FROM texts WHERE a || b <> 'hello' OR c IS NULL GROUP BY a || b
