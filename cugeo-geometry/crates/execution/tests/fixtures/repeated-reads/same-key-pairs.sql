SELECT a.id, a.label, b.id AS other, b.k FROM rr a JOIN rr b ON a.k = b.k AND a.id < b.id
