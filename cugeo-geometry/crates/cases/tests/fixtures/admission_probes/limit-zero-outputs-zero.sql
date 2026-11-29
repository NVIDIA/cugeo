-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) AS n FROM (SELECT 1 FROM zone z LIMIT 0) AS limited;
