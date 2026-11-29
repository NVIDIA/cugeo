SELECT id, i4::text = '-2147483648' AS a, i8::text = '9223372036854775807' AS b FROM ints WHERE i8::text <> '0' OR i4::text = i8::text
