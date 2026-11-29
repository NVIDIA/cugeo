SELECT id, ts > TIMESTAMP '4000-01-01 BC' AND date_trunc('month', ts) <= ts FROM tx WHERE ts > TIMESTAMP '4000-01-01 BC' AND date_trunc('month', ts) <= ts
