-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) AS n FROM (SELECT z.z_zonekey FROM zone z WHERE z.z_zonekey > 2 LIMIT 1000000000000) AS limited;
