-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_tripkey, t.t_fare, next_value.value
FROM trip t
CROSS JOIN LATERAL (SELECT t.t_fare AS value) first_value
CROSS JOIN LATERAL (
  SELECT CASE WHEN first_value.value IS NULL THEN 0.0::double precision
              ELSE first_value.value END AS value
) next_value;
