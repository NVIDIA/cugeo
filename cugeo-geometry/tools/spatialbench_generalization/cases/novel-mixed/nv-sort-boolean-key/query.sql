-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- A Boolean ORDER BY key (FALSE sorts before TRUE) ahead of a unique tiebreak, under a LIMIT.
SELECT t.t_tripkey, t.t_tip > 0 AS tipped
FROM trip t
ORDER BY tipped, t.t_tripkey
LIMIT 10
