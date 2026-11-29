-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_tripkey FROM trip t WHERE date_trunc('day', t.t_pickuptime) = date_trunc('day', NULL::timestamp)
