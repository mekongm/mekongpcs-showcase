"""Offline ledger migration, ordering and crash-safety checks."""
import json
from pathlib import Path
import tempfile
import unittest

import durable_ledger as ledger


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'tracked.jsonl'
        self.legacy = Path(self.temp.name) / 'legacy.jsonl'

    def write(self, path, rows):
        path.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')

    def test_merge_dedupes_full_rows_and_orders_across_files(self):
        a = {'ts': '2026-12-05T10:00:00Z', 'event': 'intent', 'intent_id': 'i'}
        b = {'ts': '2026-12-05T11:00:00Z', 'event': 'step', 'intent_id': 'i', 'step': 'thumbnail'}
        c = {**b, 'ts': '2026-12-05T13:00:00+01:00', 'step': 'captions'}
        self.write(self.legacy, [a, c])
        self.write(self.path, [dict(reversed(list(a.items()))), b])
        self.assertEqual(ledger.read(self.path, self.legacy), [a, b, c])
        legacy_bytes = self.legacy.read_bytes()
        self.assertEqual(ledger.migrate(self.path, self.legacy), 1)
        self.assertEqual(ledger.migrate(self.path, self.legacy), 0)
        self.assertEqual(self.legacy.read_bytes(), legacy_bytes)
        self.legacy.unlink()  # fresh clone has only the committed file
        self.assertEqual(ledger.read(self.path), [a, b, c])

    def test_append_preserves_valid_final_row_without_newline(self):
        self.write(self.path, [{'event': 'intent'}])
        ledger.append(self.path, {'event': 'inserted'})
        self.assertEqual(ledger.read(self.path), [{'event': 'intent'}, {'event': 'inserted'}])

    def test_torn_or_non_object_ledger_blocks_append_without_losing_evidence(self):
        for text in ('{"event":', '[]'):
            self.legacy.write_text(text, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'unreadable ledger'):
                ledger.append(self.path, {'event': 'intent'}, self.legacy)
            self.assertFalse(self.path.exists())
            self.assertEqual(self.legacy.read_text(), text)

    def test_missing_is_empty_and_reads_write_nothing(self):
        self.assertEqual(ledger.read(self.path, self.legacy), [])
        self.assertFalse(self.path.exists())
        self.assertFalse(self.legacy.exists())


if __name__ == '__main__':
    unittest.main()
