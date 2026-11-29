SELECT a.id FROM so a WHERE EXISTS (SELECT 1 FROM so b WHERE b.k = a.k AND b.id <> a.id)
