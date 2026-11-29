SELECT id, f * 0::float8, f * -0.0::float8, f * 'NaN'::float8, f * 'Infinity'::float8, f * NULL::float8, f + (f - f) * 0.125 FROM tx
