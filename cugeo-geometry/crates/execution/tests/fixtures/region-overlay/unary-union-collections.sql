-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
SELECT id, ST_UnaryUnion(ST_GeomFromWKB(g)) FROM unary_collections
