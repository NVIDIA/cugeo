# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""View producers preserve Python values and schema through Arrow C exchange."""
import unittest

import pyarrow as pa
import pyarrow.compute as pc


class ViewExport(unittest.TestCase):
    def test_invalid_utf8_cannot_be_cast_to_string_view(self):
        with self.assertRaises(pa.ArrowInvalid):
            pc.cast(pa.array([b'valid', b'\xff', None, b''], type=pa.binary()), pa.string_view())

    def test_cast_views_round_trip_c_array_and_stream(self):
        text = [None, '', 'lake', 'lake', 'é', '水', '😀', 'abcdefghijkl']
        for values, ordinary, view in [(text, pa.string(), pa.string_view()),
                                       ([v.encode() if v is not None else None for v in text],
                                        pa.binary(), pa.binary_view())]:
            with self.subTest(type=view):
                array = pc.cast(pa.array(values, type=ordinary), view)
                array.validate(full=True)
                schema, capsule = array.__arrow_c_array__()
                restored = pa.Array._import_from_c_capsule(schema, capsule)
                self.assertEqual(restored.type, view)
                self.assertEqual(restored.to_pylist(), values)
                batch = pa.record_batch([array], names=['value'])
                schema, capsule = batch.__arrow_c_array__()
                restored_batch = pa.RecordBatch._import_from_c_capsule(schema, capsule)
                self.assertEqual(restored_batch.schema, pa.schema([('value', view)]))
                self.assertEqual(restored_batch.to_pydict(), {'value': values})
                table = pa.Table.from_batches([batch, batch])
                reader = pa.RecordBatchReader._import_from_c_capsule(table.__arrow_c_stream__())
                restored_table = reader.read_all()
                self.assertEqual(restored_table.schema, pa.schema([('value', view)]))
                self.assertEqual(restored_table.to_pydict(), {'value': values + values})


if __name__ == '__main__':
    unittest.main()
