-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_tripkey, date_trunc('day', TIMESTAMP '2020-01-02 03:04:05') AS d FROM trip t ORDER BY t.t_tripkey LIMIT 5
