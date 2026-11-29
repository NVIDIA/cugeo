# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental file adapter shared by the Rust pilot tools, not a public format."""
import struct


def write_header(stream, zones, srid=0):
    stream.write((b'SXWKB\x01Z\0' if zones else b'SXWKB\x01P\0') + struct.pack('<i', srid))


def write_row(stream, wkb, key=None, *, zones=False):
    if zones:
        stream.write(b'\0' if key is None else b'\1' + struct.pack('<q', key))
    stream.write(struct.pack('<Q', 2**64-1 if wkb is None else len(wkb)))
    if wkb is not None:
        stream.write(wkb)


def read_rows(path, *, zones=False, max_row_bytes=64*1024**2):
    with open(path, 'rb') as stream:
        def exact(n):
            value = stream.read(n)
            if len(value) != n:
                raise ValueError('Truncated framed WKB')
            return value
        header = exact(12)
        if header[:8] != (b'SXWKB\x01Z\0' if zones else b'SXWKB\x01P\0'):
            raise ValueError('Invalid framed WKB header')
        if struct.unpack('<i', header[8:])[0] != 0:
            raise ValueError('Performance adapter requires original SRID 0')
        while first := stream.read(1):
            key = None
            if zones:
                if first not in (b'\0', b'\1'):
                    raise ValueError('Invalid nullable ID tag')
                if first == b'\1':
                    key = struct.unpack('<q', exact(8))[0]
                length = struct.unpack('<Q', exact(8))[0]
            else:
                length = struct.unpack('<Q', first + exact(7))[0]
            if length == 2**64-1:
                wkb = None
            else:
                if length > max_row_bytes:
                    raise ValueError('WKB exceeds per-row limit')
                wkb = exact(length)
            yield wkb, key

