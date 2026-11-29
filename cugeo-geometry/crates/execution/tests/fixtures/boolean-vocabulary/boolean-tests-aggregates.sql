SELECT i8, bool_and(b) IS TRUE AS a, bool_or(c) IS FALSE AS o, bool_and(b) IS UNKNOWN AS u FROM vals GROUP BY i8
