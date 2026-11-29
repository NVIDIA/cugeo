SELECT id, LAG(x, 1, NULL) OVER (ORDER BY id), LAG(id, 1, 0) OVER (ORDER BY id),
       LAG(x, 1, 1.5) OVER (ORDER BY id), LEAD(f, 2, 0) OVER (ORDER BY id),
       LEAD(x, 1, y) OVER (ORDER BY id), LAG(ts, 1, d) OVER (ORDER BY id),
       LAG(g, 1, 'none') OVER (ORDER BY id), LAG(x, -2, -1) OVER (ORDER BY id),
       LEAD(d, 1, DATE '2000-01-01') OVER (ORDER BY id)
FROM wt
