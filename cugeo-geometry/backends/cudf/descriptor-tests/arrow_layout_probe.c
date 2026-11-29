// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/arrow_c_abi.h"
#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
#define ARROW_ALIGNOF(T) alignof(T)
#else
#define ARROW_ALIGNOF(T) offsetof(struct { char prefix; T value; }, value)
#endif

#define LAYOUT(T) printf("S %s %zu %zu\n", #T, sizeof(struct T), (size_t)ARROW_ALIGNOF(struct T))
#define FIELD(T, F) printf("F %s %s %zu\n", #T, #F, offsetof(struct T, F))

int main(void) {
    LAYOUT(ArrowSchema);
    FIELD(ArrowSchema, format); FIELD(ArrowSchema, name); FIELD(ArrowSchema, metadata);
    FIELD(ArrowSchema, flags); FIELD(ArrowSchema, n_children); FIELD(ArrowSchema, children);
    FIELD(ArrowSchema, dictionary); FIELD(ArrowSchema, release); FIELD(ArrowSchema, private_data);
    LAYOUT(ArrowArray);
    FIELD(ArrowArray, length); FIELD(ArrowArray, null_count); FIELD(ArrowArray, offset);
    FIELD(ArrowArray, n_buffers); FIELD(ArrowArray, n_children); FIELD(ArrowArray, buffers);
    FIELD(ArrowArray, children); FIELD(ArrowArray, dictionary); FIELD(ArrowArray, release);
    FIELD(ArrowArray, private_data);
    LAYOUT(ArrowDeviceArray);
    FIELD(ArrowDeviceArray, array); FIELD(ArrowDeviceArray, device_id);
    FIELD(ArrowDeviceArray, device_type); FIELD(ArrowDeviceArray, sync_event);
    FIELD(ArrowDeviceArray, reserved);
    return 0;
}
