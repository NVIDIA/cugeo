-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) AS n FROM zone z WHERE ST_Touches(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(z.z_boundary));
