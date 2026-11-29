SELECT id FROM (SELECT id, a / b AS q FROM qa) d WHERE q > 0 OR q IS NULL
