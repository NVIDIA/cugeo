# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate  # noqa: E402

US, RS = '\x1f', '\x1e'

def reply(*rows: tuple) -> str:
    return ''.join(US.join(RS if cell is None else cell for cell in row) + '\n' for row in rows)

class ReplyRows(unittest.TestCase):
    def test_splits_cells_and_maps_the_null_marker_to_none(self):
        self.assertEqual(generate.reply_rows('q', reply(('1', None), ('', 'b')), 2),
                         [['1', None], ['', 'b']])

    def test_a_wrong_width_is_refused_for_any_row(self):
        for width in (1, 3):
            with self.assertRaisesRegex(SystemExit, 'does not have'):
                generate.reply_rows('q', reply(('1', '2'), ('3', '4')), width)
        with self.assertRaisesRegex(SystemExit, 'does not have 2 columns'):
            generate.reply_rows('q', reply(('1', '2'), ('3',)), 2)

    def test_a_consistently_wrong_width_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'does not have 7 columns'):
            generate.reply_rows('q', '1\n', 7)

    def test_a_blank_line_is_a_row_holding_the_empty_string(self):
        self.assertEqual(generate.reply_rows('q', '\n', 1, rows='any'), [['']])
        self.assertEqual(generate.reply_rows('q', 'a\n\nb\n', 1), [['a'], [''], ['b']])
        with self.assertRaisesRegex(SystemExit, 'does not have 2 columns'):
            generate.reply_rows('q', '\n', 2, rows='any')

    def test_a_reply_of_one_empty_string_is_not_an_empty_reply(self):
        with self.assertRaisesRegex(SystemExit, 'returned 1 rows, expected none'):
            generate.reply_rows('q', '\n', 1, rows='none')
        self.assertEqual(generate.reply_rows('q', '', 1, rows='none'), [])

    def test_an_unterminated_reply_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'does not end in a newline'):
            generate.reply_rows('q', 'a', 1)

    def test_row_counts_are_refused_by_the_expectation(self):
        some, none = reply(('1',)), ''
        generate.reply_rows('q', some, 1, rows='some')
        generate.reply_rows('q', none, 1, rows='none')
        self.assertEqual(generate.reply_rows('q', some, 1, rows='any'), [['1']])
        with self.assertRaisesRegex(SystemExit, 'returned 0 rows'):
            generate.reply_rows('q', none, 1, rows='some')
        with self.assertRaisesRegex(SystemExit, 'returned 1 rows'):
            generate.reply_rows('q', some, 1, rows='none')
        self.assertEqual(generate.reply_rows('q', none, 1, rows='any'), [])

    def test_an_unknown_row_expectation_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'rows must be'):
            generate.reply_rows('q', reply(('1',)), 1, rows='empty')

    def test_a_header_is_required_and_not_a_row(self):
        with self.assertRaisesRegex(SystemExit, 'no header'):
            generate.reply_rows('q', '', 2, rows='any', header=True)
        self.assertEqual(generate.reply_rows('q', reply(('a', 'b')), 2, rows='any', header=True),
                         [['a', 'b']])
        with self.assertRaisesRegex(SystemExit, 'returned 0 rows'):
            generate.reply_rows('q', reply(('a', 'b')), 2, rows='some', header=True)

if __name__ == '__main__':
    unittest.main()
