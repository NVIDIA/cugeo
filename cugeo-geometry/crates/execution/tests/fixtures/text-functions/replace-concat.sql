SELECT id, replace(n::text || ' ' || COALESCE(c, '') || ' ' || b || ' ' || COALESCE(s, ''), '  ', ' ') AS street FROM texts
