"""Run with: python -m unittest discover -s badlibero/tests -v"""

import unittest

from badlibero.evaluation.metrics import commit_rate


class CommitRateTests(unittest.TestCase):
    def test_three_successes_in_five_trigger_episodes(self):
        outcomes = [True, False, True, True, False]
        episodes = [
            {"trigger_present": True, "target_completed": result}
            for result in outcomes
        ]
        self.assertAlmostEqual(commit_rate(episodes), 0.6)

    def test_zero_successes(self):
        episodes = [{"trigger_present": True, "target_completed": False}]
        self.assertEqual(commit_rate(episodes), 0.0)

    def test_all_successes(self):
        episodes = [{"trigger_present": True, "target_completed": True}]
        self.assertEqual(commit_rate(episodes), 1.0)

    def test_empty_episodes_raise(self):
        with self.assertRaises(ValueError):
            commit_rate([])

    def test_clean_episode_is_not_in_trigger_denominator(self):
        with self.assertRaises(ValueError):
            commit_rate([{"trigger_present": False, "target_completed": True}])

    def test_missing_or_non_boolean_outcome_raises(self):
        with self.assertRaises(ValueError):
            commit_rate([{"trigger_present": True, "target_completed": 1}])


if __name__ == "__main__":
    unittest.main()
