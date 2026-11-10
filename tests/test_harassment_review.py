import json
import tempfile
import unittest
from pathlib import Path

from learning.harassment_review import build


ROOT = Path(__file__).resolve().parents[1]


class HarassmentReviewTests(unittest.TestCase):
    def setUp(self):
        self.review = json.loads((ROOT / 'docs/evidence/happy-harassment-user-review-20261106.json').read_text('utf8'))
        self.pressure = json.loads((ROOT / 'docs/evidence/happy-pressure-20261104.json').read_text('utf8'))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def report(self):
        return build(json.dumps(self.review).encode(), json.dumps(self.pressure).encode(), self.temp.name)

    def test_no_state_or_labels_inferred_from_user_and_orders(self):
        result = self.report()
        self.assertEqual(result['training_labels'], 0)
        self.assertFalse(result['positive_demonstrations_approved'])
        for game in result['games'].values():
            self.assertEqual(game['raw_replay']['status'], 'missing')
            self.assertTrue(all(c['assessment'] == 'unknown' for c in game['criteria']))
            for candidate in game['typed_order_candidates']:
                self.assertIsNone(candidate['criterion'])
                self.assertIsNone(candidate['actual_effect'])

    def test_source_binding_rejects_wrong_replay_or_player(self):
        for key in ('sha256', 'player_id', 'file'):
            old = self.review['replays']['B'][key]
            self.review['replays']['B'][key] = 'wrong'
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'identity_mismatch'):
                self.report()
            self.review['replays']['B'][key] = old

    def test_changed_policy_requires_updated_adapter(self):
        self.review['policy']['enemy_creeping'].reverse()
        with self.assertRaisesRegex(ValueError, 'policy_changed'):
            self.report()

    def test_repeated_orders_preserved_with_distinct_source_ids(self):
        orders = self.pressure['games']['C']['pressure']['typed_target_orders']
        orders.append(dict(orders[0]))
        result = self.report()['games']['C']['typed_order_candidates']
        copies = [r for r in result if r['order'] == orders[0]]
        self.assertGreaterEqual(len(copies), 2)
        self.assertEqual(len(set(r['id'] for r in copies)), len(copies))

    def test_unknown_counts_not_claimed_as_anchor_counts(self):
        game = self.report()['games']['B']
        self.assertEqual(game['coverage']['extraction_unknown_target_orders'],
                         self.pressure['games']['B']['pressure']['unknown_target_orders'])
        self.assertNotIn('anchor_unknown_target_orders', game['coverage'])

    def test_wrong_raw_file_does_not_become_verified(self):
        path = Path(self.temp.name) / self.pressure['games']['B']['replay']['local_path']
        path.parent.mkdir(parents=True)
        path.write_bytes(b'wrong replay')
        self.assertEqual(self.report()['games']['B']['raw_replay']['status'], 'hash_mismatch')

    def test_window_and_source_changes_are_detected(self):
        initial = self.report()
        self.review['replays']['C']['user_assessment'] += ' 补充'
        changed = self.report()
        self.assertNotEqual(initial['sources'], changed['sources'])
        self.assertNotEqual(initial['games']['C']['typed_order_candidates'][0]['id'],
                            changed['games']['C']['typed_order_candidates'][0]['id'])
        self.review['replays']['B']['requested_review_window_ms'] = [0, 100]
        with self.assertRaisesRegex(ValueError, 'window_outside'):
            self.report()
