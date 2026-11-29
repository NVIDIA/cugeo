SELECT id, COUNT(*) OVER (ORDER BY d RANGE '2 days' PRECEDING) FROM we WHERE g = 'dhi_many'
