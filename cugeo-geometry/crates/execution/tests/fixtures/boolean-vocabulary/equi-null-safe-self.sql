SELECT a.id, b.id AS other FROM vals a JOIN vals b ON a.i4 IS NOT DISTINCT FROM b.i4 AND a.t = b.t
