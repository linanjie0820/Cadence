"""Check the streaming policy on CPU without neural network weights."""

import unittest
from inference import policy, preview, repetition


class PolicyTest(unittest.TestCase):
    def test_training_only_targets(self):
        from training.early_release import close_gap

        # A matching candidate earns timing credit only if new content remains.
        points = [(3, 2, 1, 9, [0.0] * 75), (5, 4, 2, 8, [1.0] * 75)]
        first, second = close_gap(points, 9, 8, True)
        self.assertFalse(first["agree"])
        self.assertTrue(second["agree"])
        self.assertEqual(first["reward"], 0.0)
        self.assertGreater(second["reward"], 0.0)
        self.assertEqual(first["future"], second["reward"])
        self.assertEqual(second["future"], 0.0)
        self.assertFalse(any(x["reward"] for x in close_gap(points, 9, 8, False)))

    def test_onset_labels(self):
        from training.onset import read_labels

        row = '{"sample_id":"example","speech":[0.0,0.96]}'
        self.assertEqual(read_labels([row]), {"example": [0.0, 0.96]})
        with self.assertRaises(ValueError):
            read_labels([row, row])
        with self.assertRaises(ValueError):
            read_labels([row.replace("0.96", "1.2")])

    def test_boundary(self):
        self.assertEqual(policy.BIASES, (2.0, 0.5, -0.25, -0.875, -1.3125))
        self.assertTrue(policy.admit([False, True], 0.9))
        self.assertFalse(policy.admit([True, True, True, False], 0.99))
        self.assertTrue(policy.admit([True, True, False, True], 0.0))
        self.assertFalse(policy.active([0.9] * 7))
        self.assertTrue(policy.active([0.9] * 8))

    def test_relaxation_and_reset(self):
        g = policy.Gate(-1)
        for step in range(1, 21):
            write, bias, _ = g.step(-40.0, True, True)
            self.assertEqual(write, step == 20)
            expected = {12: -1.0, 13: -0.75, 16: 0.0, 17: 0.75, 20: 3.0}
            if step in expected:
                self.assertAlmostEqual(bias, expected[step])
        self.assertEqual(g.count, 0)
        for step in range(100):
            self.assertFalse(g.step(-40.0, False, True)[0])
        self.assertTrue(g.step(30.0, True, True)[0])

    def test_preview(self):
        h = preview.History("zh")
        raw = (21, -0.4, 1.7, 0.2, -0.5)
        joint = (21, -0.15, 2.7, -0.2, -0.28)
        self.assertIsNone(h.features(None, 1.0, 1))
        word = preview.describe(2, raw, joint, " the", " book")
        self.assertEqual(len(h.features(word, 0.5, 2)), 75)
        self.assertTrue(preview.eligible("zh", word))
        self.assertFalse(preview.eligible("en", word))
        self.assertFalse(preview.eligible("zh", preview.describe(2, raw, joint, " the", "re")))
        self.assertFalse(policy.release(0.59, 1.0, 0.0))
        self.assertTrue(policy.release(0.96, 0.4, 0.1))

    def test_commit_guard(self):
        self.assertEqual(repetition.trim([9], [[9], [9]]), [])
        self.assertEqual(repetition.trim([5] + [1, 2] * 5), [5])
        self.assertEqual(repetition.trim([5, 1, 2]), [5, 1, 2])


if __name__ == "__main__":
    unittest.main()
